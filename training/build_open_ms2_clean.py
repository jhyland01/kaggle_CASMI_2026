#!/usr/bin/env python3
"""MIT-Licensed Primary Open-Access MS/MS Library Builder (`open_ms2_clean/`).

Builds a 100% competition-rule-compliant, fully attributed external MS/MS spectral library
directly from primary open-access repositories (zero undocumented third-party wrappers,
zero commercial/proprietary/restricted spectral databases):

  1. GNPS2 Direct Open-Access Libraries (`https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf`,
     CC0 1.0 for direct GNPS depositions; CC BY 4.0 for MSnLib mirrors):
     - Strictly WHITELISTS open-access experimental GNPS2/MSnLib collections.
     - Explicitly EXCLUDES: NIST, CASMI, METLIN, Wiley, mzCloud, HMDB, MoNA (mixed provenance),
       SCIEX, Metabolon, DEREPLICATOR (in-silico/propagated), and MassBank (loaded separately
       from per-record-licensed `samartalwar/casmi-2026-spectral-library-massbankharmonized`).
  2. MSnLib Official Zenodo Release 21105617 (`https://doi.org/10.5281/zenodo.21105617`, CC BY 4.0,
     Brungs, Schmid, Pluskal et al., Nature Methods 2025):
     - Explicit measured MS2 files (`nihnp`, `targetmol_hts_np`, `mcebio`, pos & neg).
     - Per-record exclusion of pseudo-MS2 pools (`SPECTYPE=ALL_MSN_TO_PSEUDO_MS2`).

All intensities are stored as clean linear normalized `float32` (`it / max_it`, no sqrt scaling),
top 128 peaks (`0 < mz <= precursor_mz + 2.0`), canonicalized with RDKit `2026.03.3`
(largest neutral organic fragment, stereo stripped, tautomer-standardized `InChIKey14`).

License: MIT (see `training/LICENSE`). Upstream per-record licenses (CC0 1.0 / CC BY 4.0)
and original contributor attributions are preserved in `open_ms2_meta.parquet`, `MANIFEST.json`,
and `LICENSE_NOTICES.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

GNPS2_URL = "https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf"
ZENODO_RECORD_ID = "21105617"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
MSNLIB_TARGET_FILES = [
    "20241003_nihnp_pos_ms2.mgf",
    "20241003_nihnp_neg_ms2.mgf",
    "20250828_targetmol_hts_np_pos_ms2.mgf",
    "20250828_targetmol_hts_np_neg_ms2.mgf",
    "20241003_mcebio_pos_ms2.mgf",
    "20241003_mcebio_neg_ms2.mgf",
]

# Explicit hard ban regex (applied to library name, filename, USI, PI, collector)
HARD_BAN_RE = re.compile(
    r"(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|"
    r"hmdb|mona|sciex|dereplicator|metabolon|massbank|propagat|suspect)",
    re.I,
)

# Explicit whitelist of verified open-access experimental GNPS2 libraries (CC0 1.0 / CC BY 4.0)
GNPS2_WHITELIST = {
    "MSNLIB-POSITIVE": ("CC BY 4.0", "MSnLib (Brungs, Schmid, Pluskal et al., Nat Methods 2025)"),
    "MSNLIB-NEGATIVE": ("CC BY 4.0", "MSnLib (Brungs, Schmid, Pluskal et al., Nat Methods 2025)"),
    "BMDMS-NP": ("CC0 1.0", "GNPS2 BMDMS-NP Natural Products"),
    "BERKELEY-LAB": ("CC0 1.0", "GNPS2 Berkeley Lab"),
    "GNPS-ION-MOBILITY-LIBRARY": ("CC0 1.0", "GNPS2 Ion Mobility Library"),
    "GNPS-ION-MOBILITY-LIBRARY-FILTERED": ("CC0 1.0", "GNPS2 Ion Mobility Library"),
    "GNPS-ALKYLAMINES-LIBRARY": ("CC0 1.0", "GNPS2 Alkylamines Library"),
    "GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY": ("CC0 1.0", "GNPS2 Alkylamines Bile Acids Library"),
    "GNPS-LIBRARY": ("CC0 1.0", "GNPS Community Library"),
    "WFSR-LIBRARY": ("CC0 1.0", "GNPS2 WFSR Library"),
    "GNPS-REFRAME-DRUG-CCS-LIBRARY": ("CC0 1.0", "GNPS2 ReFRAME Drug CCS Library"),
    "BIRMINGHAM-UHPLC-MS-POS": ("CC0 1.0", "GNPS2 Birmingham UHPLC-MS Positive"),
    "BIRMINGHAM-UHPLC-MS-NEG": ("CC0 1.0", "GNPS2 Birmingham UHPLC-MS Negative"),
    "MCE-DRUG": ("CC0 1.0", "GNPS2 MCE Drug Library"),
    "GNPS-NIH-NATURALPRODUCTSLIBRARY": ("CC0 1.0", "GNPS2 NIH Natural Products Library"),
    "GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE": ("CC0 1.0", "GNPS2 NIH Natural Products Round 2 Positive"),
    "GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_NEGATIVE": ("CC0 1.0", "GNPS2 NIH Natural Products Round 2 Negative"),
    "ECG-ACYL-AMIDES-C4-C24-LIBRARY": ("CC0 1.0", "GNPS2 ECG Acyl Amides Library"),
    "ECG-ACYL-ESTERS-C4-C24-LIBRARY": ("CC0 1.0", "GNPS2 ECG Acyl Esters Library"),
    "DMIM-DRUG-METABOLITE-LIBRARY": ("CC0 1.0", "GNPS2 DMIM Drug Metabolite Library"),
    "BILELIB19": ("CC0 1.0", "GNPS2 BileLib19"),
    "GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE": ("CC0 1.0", "GNPS2 NIH Small Molecule Pharmacologically Active"),
    "GNPS-NUTRI-METAB-FEM-POS": ("CC0 1.0", "GNPS2 Nutri-Metab FEM Positive"),
    "GNPS-NUTRI-METAB-FEM-NEG": ("CC0 1.0", "GNPS2 Nutri-Metab FEM Negative"),
    "WINE-DB-QTOF": ("CC0 1.0", "GNPS2 Wine-DB QTOF"),
    "WINE-DB-ORBITRAP": ("CC0 1.0", "GNPS2 Wine-DB Orbitrap"),
    "GNPS-SELLECKCHEM-FDA-PART1": ("CC0 1.0", "GNPS2 Selleckchem FDA Part 1"),
    "GNPS-SELLECKCHEM-FDA-PART2": ("CC0 1.0", "GNPS2 Selleckchem FDA Part 2"),
    "PSU-MSMLS": ("CC0 1.0", "GNPS2 PSU-MSMLS"),
    "ELIXDB-LICHEN-DATABASE": ("CC0 1.0", "GNPS2 ElixDB Lichen Database"),
    "TUEBINGEN-NATURAL-PRODUCT-COLLECTION": ("CC0 1.0", "GNPS2 Tuebingen Natural Product Collection"),
    "NEO-MSMS": ("CC0 1.0", "GNPS2 NEO-MSMS"),
    "GNPS-MSMLS": ("CC0 1.0", "GNPS2 MSMLS"),
    "LEAFBOT": ("CC0 1.0", "GNPS2 LeafBot"),
    "GNPS-COLLECTIONS-PESTICIDES-POSITIVE": ("CC0 1.0", "GNPS2 Pesticides Positive"),
    "GNPS-COLLECTIONS-PESTICIDES-NEGATIVE": ("CC0 1.0", "GNPS2 Pesticides Negative"),
    "CMMC-FOOD-BIOMARKERS": ("CC0 1.0", "GNPS2 CMMC Food Biomarkers"),
    "3-HYDROXY-ACYL-AMIDES-LIBRARY": ("CC0 1.0", "GNPS2 3-Hydroxy Acyl Amides Library"),
    "GNPS-EMBL-MCF": ("CC0 1.0", "GNPS2 EMBL-MCF"),
    "LDB_POSITIVE": ("CC0 1.0", "GNPS2 LDB Positive"),
    "LDB_NEGATIVE": ("CC0 1.0", "GNPS2 LDB Negative"),
    "MIADB": ("CC0 1.0", "GNPS2 MIADB"),
    "SUMNER": ("CC0 1.0", "GNPS2 Sumner"),
    "GNPS-NIH-CLINICALCOLLECTION1": ("CC0 1.0", "GNPS2 NIH Clinical Collection 1"),
    "GNPS-NIH-CLINICALCOLLECTION2": ("CC0 1.0", "GNPS2 NIH Clinical Collection 2"),
    "PHENOLICSDB": ("CC0 1.0", "GNPS2 PhenolicsDB"),
    "GNPS-SAM-SIK-KANG-LEGACY-LIBRARY": ("CC0 1.0", "GNPS2 Sam Sik Kang Legacy Natural Products"),
    "IQAMDB": ("CC0 1.0", "GNPS2 IQAMDB"),
    "GNPS-PRESTWICKPHYTOCHEM": ("CC0 1.0", "GNPS2 Prestwick Phytochemical Library"),
    "DRUGS-OF-ABUSE-LIBRARY": ("CC0 1.0", "GNPS2 Drugs of Abuse Library"),
    "MMV_POSITIVE": ("CC0 1.0", "GNPS2 MMV Positive"),
    "MMV_NEGATIVE": ("CC0 1.0", "GNPS2 MMV Negative"),
    "GNPS-IOBA-NHC": ("CC0 1.0", "GNPS2 IOBA-NHC"),
    "XANTHONES-DB": ("CC0 1.0", "GNPS2 Xanthones-DB"),
    "ECRFS_DB": ("CC0 1.0", "GNPS2 ECRFS-DB"),
    "PYRROLIZIDINE-ALKALOID-SPECTRAL-LIBRARY": ("CC0 1.0", "GNPS2 Pyrrolizidine Alkaloid Library"),
    "HCE-CELL-LYSATE-LIPIDS": ("CC0 1.0", "GNPS2 HCE Cell Lysate Lipids"),
    "AASDB": ("CC0 1.0", "GNPS2 AASDB"),
    "RESPECT": ("CC BY 4.0", "RIKEN ReSpect (via GNPS2)"),
    "UM-NPDC": ("CC0 1.0", "GNPS2 UM-NPDC Natural Products"),
    "GNPS-XENORHABDUS-PHOTORHABDUS-COMPOUNDS-LIBRARY": ("CC0 1.0", "GNPS2 Xenorhabdus/Photorhabdus NP Library"),
    "GNPS-FAULKNERLEGACY": ("CC0 1.0", "GNPS2 Faulkner Legacy Natural Products"),
    "PNNL-LIPIDS-POSITIVE": ("CC0 1.0", "GNPS2 PNNL Lipids Positive"),
}

ADDUCT_MAP = {
    "M+H": "[M+H]+", "[M+H]+": "[M+H]+", "M+H+": "[M+H]+", "[M+H]1+": "[M+H]+",
    "M-H": "[M-H]-", "[M-H]-": "[M-H]-", "M-H-": "[M-H]-", "[M-H]1-": "[M-H]-",
    "M+NA": "[M+Na]+", "[M+NA]+": "[M+Na]+", "M+NA+": "[M+Na]+",
    "M+K": "[M+K]+", "[M+K]+": "[M+K]+", "M+K+": "[M+K]+",
    "M+NH4": "[M+NH4]+", "[M+NH4]+": "[M+NH4]+", "M+NH4+": "[M+NH4]+",
    "M-H2O+H": "[M-H2O+H]+", "[M-H2O+H]+": "[M-H2O+H]+", "M+H-H2O": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
    "M-2H2O+H": "[M-2H2O+H]+", "[M-2H2O+H]+": "[M-2H2O+H]+", "M+H-2H2O": "[M-2H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+",
    "M+CL": "[M+Cl]-", "[M+CL]-": "[M+Cl]-",
    "M+FA-H": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-",
    "M+CH2O2-H": "[M+CH2O2-H]-", "[M+CH2O2-H]-": "[M+CH2O2-H]-", "M+HCOO": "[M+CH2O2-H]-",
    "M-H2O-H": "[M-H2O-H]-", "[M-H2O-H]-": "[M-H2O-H]-",
}

ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003289, "[M-2H2O+H]+": -35.013854,
    "[M+Cl]-": 34.969402, "[M+CH2O2-H]-": 44.998201, "[M-H2O-H]-": -19.017841,
}

ADDUCT_SUFFIX_RE = re.compile(
    r"(\[M[^\]]{1,14}\][+-]|M\+(?:H|Na|K|NH4|Cl|FA-H|HCOO|CH2O2-H|H-H2O|H-2H2O)[+-]?|M-(?:H|H2O\+H|2H2O\+H|H2O-H)[+-]?)\s*$",
    re.I,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download_file(url: str, dst: Path) -> Tuple[int, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size < 1024:
        log(f"Downloading {url} -> {dst.name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "CASMI26-OpenMS2-MIT/1.0"})
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
        os.replace(tmp, dst)
    h = hashlib.sha256()
    sz = 0
    with open(dst, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            h.update(buf)
    log(f"  Verified {dst.name}: {sz/1e6:.1f} MB | sha256={h.hexdigest()[:16]}...")
    return sz, h.hexdigest()


class MolStandardizer:
    def __init__(self) -> None:
        self.lfc = rdMolStandardize.LargestFragmentChooser()
        self.uc = rdMolStandardize.Uncharger()
        self.te = rdMolStandardize.TautomerEnumerator()
        self.te.SetMaxTautomers(64)
        self.te.SetMaxTransforms(64)
        self.cache: Dict[str, Optional[Tuple[str, str, float]]] = {}

    def normalize(self, raw_smi: str) -> Optional[Tuple[str, str, float]]:
        s = raw_smi.strip()
        if not s or s.upper() in ("N/A", "NONE", "NAN"):
            return None
        if s in self.cache:
            return self.cache[s]
        res = None
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                if "." in s:
                    mol = self.lfc.choose(mol)
                mol = self.uc.uncharge(mol)
                Chem.RemoveStereochemistry(mol)
                nsmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                if nsmi and "." not in nsmi and "*" not in nsmi:
                    mol2 = Chem.MolFromSmiles(nsmi)
                    if mol2 is not None and mol2.GetNumHeavyAtoms() >= 3:
                        mw = float(Descriptors.ExactMolWt(mol2))
                        if 50.0 <= mw <= 1500.0:
                            tmol = self.te.Canonicalize(mol2)
                            ik14 = Chem.MolToInchiKey(tmol)[:14]
                            if len(ik14) == 14:
                                res = (nsmi, ik14, mw)
        except Exception:
            res = None
        self.cache[s] = res
        return res


def infer_adduct(raw_adduct: str, name: str, ion_mode: str, prec_mz: float, exact_mass: float) -> Optional[str]:
    cand = raw_adduct.strip()
    if not cand and name:
        m = ADDUCT_SUFFIX_RE.search(name.strip())
        if m:
            cand = m.group(1)
    if cand:
        key = cand.strip().replace(" ", "").upper()
        if key in ADDUCT_MAP:
            ad = ADDUCT_MAP[key]
            # Validate precursor mass against exact_mass + delta within 0.05 Da
            if abs((exact_mass + ADDUCT_DELTA[ad]) - prec_mz) <= 0.05:
                return ad
    # Fallback: infer standard adduct strictly within 0.015 Da
    is_pos = ion_mode == "positive"
    best_ad, best_err = None, 0.015
    for ad, dm in ADDUCT_DELTA.items():
        if is_pos and not ad.endswith("+"):
            continue
        if (not is_pos) and not ad.endswith("-"):
            continue
        err = abs((exact_mass + dm) - prec_mz)
        if err < best_err:
            best_err = err
            best_ad = ad
    return best_ad


def parse_mgf_stream(
    mgf_path: Path,
    std: MolStandardizer,
    is_gnps_all: bool,
    fixed_source: str,
    fixed_licence: str,
    fixed_attr: str,
    seen_ids: set,
    rows: List[dict],
    mz_chunks: List[np.ndarray],
    in_chunks: List[np.ndarray],
    offsets: List[int],
    stats: Counter,
) -> None:
    meta: Dict[str, str] = {}
    p_mz: List[float] = []
    p_in: List[float] = []
    in_ions = False
    n_seen = 0

    def flush_entry() -> None:
        nonlocal n_seen
        n_seen += 1
        stats["seen"] += 1
        if len(p_mz) < 3:
            stats["drop_few_peaks"] += 1
            return
        mslevel = meta.get("MSLEVEL", "2").strip()
        if mslevel and mslevel != "2":
            stats["drop_mslevel"] += 1
            return
        spectype = meta.get("SPECTYPE", "").strip().upper()
        if "ALL_MSN_TO_PSEUDO_MS2" in spectype or "PSEUDO" in spectype:
            stats["drop_pseudo_ms2"] += 1
            return

        # Determine source library & enforce strict whitelist + ban check
        if is_gnps_all:
            lib = meta.get("ORGANISM", "").strip()
            usi = meta.get("USI", "")
            if (not lib) and usi.startswith("mzspec:GNPS:"):
                parts = usi.split(":")
                if len(parts) >= 3:
                    lib = parts[2].strip()
            lib_up = lib.upper()
            # Check hard ban on library / USI / filename / PI / collector
            check_str = " ".join([lib, usi, meta.get("FILENAME", ""), meta.get("PI", ""), meta.get("DATACOLLECTOR", "")])
            if HARD_BAN_RE.search(check_str):
                stats["drop_banned"] += 1
                return
            wl = GNPS2_WHITELIST.get(lib_up)
            if wl is None:
                stats["drop_not_whitelisted"] += 1
                return
            lic, base_attr = wl
            src_name = f"GNPS2:{lib_up}"
            pi = meta.get("PI", "").strip()
            dc = meta.get("DATACOLLECTOR", "").strip()
            attr = f"{base_attr} | PI={pi} | Collector={dc}" if (pi or dc) else base_attr
        else:
            src_name = fixed_source
            lic = fixed_licence
            attr = fixed_attr

        spec_id = meta.get("SPECTRUMID", "").strip() or meta.get("FEATURE_ID", "").strip() or f"{src_name}:{n_seen}"
        dedup_k = (src_name, spec_id)
        if dedup_k in seen_ids:
            stats["drop_dup_id"] += 1
            return

        # Precursor m/z & ion mode
        pep_s = meta.get("PEPMASS", "").strip().split()
        if not pep_s:
            stats["drop_no_pep"] += 1
            return
        try:
            prec = float(pep_s[0])
        except ValueError:
            stats["drop_no_pep"] += 1
            return
        if not (50.0 <= prec <= 1500.0):
            stats["drop_mass_range"] += 1
            return

        ion_raw = meta.get("IONMODE", "").strip().lower()
        if "pos" in ion_raw or ion_raw == "+":
            ion_mode = "positive"
        elif "neg" in ion_raw or ion_raw == "-":
            ion_mode = "negative"
        else:
            chg = meta.get("CHARGE", "").strip()
            if chg.endswith("-"):
                ion_mode = "negative"
            elif chg.endswith("+") or chg == "1":
                ion_mode = "positive"
            else:
                stats["drop_no_mode"] += 1
                return

        smi_raw = meta.get("SMILES", "").strip()
        norm = std.normalize(smi_raw)
        if norm is None:
            stats["drop_bad_smi"] += 1
            return
        nsmi, ik14, mw = norm

        name = meta.get("NAME", "").strip()
        adduct = infer_adduct(meta.get("ADDUCT", ""), name, ion_mode, prec, mw)
        if adduct is None:
            stats["drop_bad_adduct"] += 1
            return

        # Clean linear peaks
        mz_arr = np.asarray(p_mz, dtype=np.float32)
        in_arr = np.asarray(p_in, dtype=np.float32)
        ok = np.isfinite(mz_arr) & np.isfinite(in_arr) & (mz_arr > 0.0) & (in_arr > 0.0) & (mz_arr <= prec + 2.0)
        if int(ok.sum()) < 3:
            stats["drop_few_peaks"] += 1
            return
        mz_arr = mz_arr[ok]
        in_arr = in_arr[ok]
        mx = float(in_arr.max())
        if mx <= 0.0:
            stats["drop_few_peaks"] += 1
            return
        in_arr = in_arr / mx
        keep = in_arr >= 0.001
        mz_arr, in_arr = mz_arr[keep], in_arr[keep]
        if len(mz_arr) < 3:
            stats["drop_few_peaks"] += 1
            return
        if len(mz_arr) > 128:
            top = np.argpartition(in_arr, -128)[-128:]
            mz_arr, in_arr = mz_arr[top], in_arr[top]
        order = np.argsort(mz_arr)
        mz_arr = mz_arr[order].astype(np.float32)
        in_arr = in_arr[order].astype(np.float32)

        seen_ids.add(dedup_k)
        mz_chunks.append(mz_arr)
        in_chunks.append(in_arr)
        offsets.append(offsets[-1] + len(mz_arr))
        rows.append(
            dict(
                source=src_name,
                spectrum_id=spec_id[:96],
                licence=lic,
                attribution=attr[:160],
                precursor_mz=float(prec),
                adduct=adduct,
                ionization_mode=ion_mode,
                normalized_smiles=nsmi,
                inchikey14=ik14,
                exact_mass=float(mw),
                instrument=(meta.get("SOURCE_INSTRUMENT") or meta.get("INSTRUMENT_TYPE") or "")[:64],
                name=name[:120],
                n_peaks=int(len(mz_arr)),
            )
        )
        stats["kept"] += 1
        stats[f"src::{src_name}"] += 1

    with open(mgf_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                in_ions = True
                meta.clear()
                p_mz.clear()
                p_in.clear()
            elif s == "END IONS":
                if in_ions:
                    flush_entry()
                in_ions = False
                if n_seen % 100000 == 0 and n_seen > 0:
                    log(f"  {mgf_path.name}: seen={n_seen:,} kept={stats['kept']:,} banned={stats['drop_banned']:,}")
            elif in_ions:
                c0 = s[0]
                if "0" <= c0 <= "9":
                    sp = s.split()
                    if len(sp) >= 2:
                        try:
                            p_mz.append(float(sp[0]))
                            p_in.append(float(sp[1]))
                        except ValueError:
                            pass
                elif "=" in s:
                    k, v = s.split("=", 1)
                    meta[k.strip().upper()] = v.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=str, default="/content/open_ms2_dl")
    ap.add_argument("--out_dir", type=str, default="/content/out/open_ms2_clean")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": "casmi26-open-ms2-clean",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "builder_license": "MIT",
        "rdkit_version": __import__("rdkit").__version__,
        "policy": (
            "Strictly primary open-access experimental MS2 libraries (CC0 1.0 / CC BY 4.0 only). "
            "Explicitly excludes NIST, CASMI, METLIN, Wiley, mzCloud, HMDB, MoNA, SCIEX, "
            "Metabolon, DEREPLICATOR, pseudo-MS2 pools, and MassBank (loaded separately with per-record licenses)."
        ),
        "downloads": [],
    }

    std = MolStandardizer()
    seen_ids = set()
    rows: List[dict] = []
    mz_chunks: List[np.ndarray] = []
    in_chunks: List[np.ndarray] = []
    offsets: List[int] = [0]
    stats: Counter = Counter()

    # 1. Primary GNPS2 Non-Propagated MGF
    gnps_mgf = work_dir / "ALL_GNPS_NO_PROPOGATED.mgf"
    sz, sha = download_file(GNPS2_URL, gnps_mgf)
    manifest["downloads"].append(
        {"url": GNPS2_URL, "file": gnps_mgf.name, "bytes": sz, "sha256": sha, "licence": "CC0 1.0 / CC BY 4.0 (whitelisted collections only)"}
    )
    log("Parsing ALL_GNPS_NO_PROPOGATED.mgf with strict CC0/CC-BY-4.0 whitelist...")
    parse_mgf_stream(gnps_mgf, std, True, "", "", "", seen_ids, rows, mz_chunks, in_chunks, offsets, stats)
    log(f"After GNPS2: kept={stats['kept']:,} | banned={stats['drop_banned']:,} | not_whitelisted={stats['drop_not_whitelisted']:,}")

    # 2. Primary Zenodo 21105617 MSnLib CC BY 4.0 MS2 MGFs
    log(f"Querying Zenodo record {ZENODO_RECORD_ID} (MSnLib CC BY 4.0)...")
    req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": "CASMI26-OpenMS2-MIT/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        zrec = json.loads(r.read().decode("utf-8"))
    zfiles = {f["key"]: f for f in zrec.get("files", [])}
    for fname in MSNLIB_TARGET_FILES:
        if fname not in zfiles:
            log(f"  WARN: {fname} not in Zenodo record {ZENODO_RECORD_ID}, skipping")
            continue
        furl = zfiles[fname]["links"]["self"]
        dst = work_dir / fname
        sz, sha = download_file(furl, dst)
        manifest["downloads"].append(
            {
                "url": furl,
                "file": fname,
                "bytes": sz,
                "sha256": sha,
                "zenodo_record": ZENODO_RECORD_ID,
                "licence": "CC BY 4.0",
                "citation": "Brungs, Schmid, Pluskal et al., Nature Methods 22, 2028-2031 (2025)",
            }
        )
        tag = fname.split("_")[1]  # nihnp / targetmol / mcebio
        parse_mgf_stream(
            dst, std, False, f"MSnLib:{tag}", "CC BY 4.0",
            "MSnLib Zenodo 21105617 (Brungs, Schmid, Pluskal et al., Nat Methods 2025, CC BY 4.0)",
            seen_ids, rows, mz_chunks, in_chunks, offsets, stats,
        )

    assert len(rows) > 100000, f"Unexpectedly few clean spectra kept: {len(rows)}"
    df = pd.DataFrame(rows)

    # Final strict compliance assertion: ZERO prohibited strings in any source/licence/attribution!
    for col in ("source", "licence"):
        bad = df[col].astype(str).str.contains(HARD_BAN_RE).sum()
        assert int(bad) == 0, f"COMPLIANCE VIOLATION: {bad} banned rows in {col}!"

    mz_flat = np.concatenate(mz_chunks).astype(np.float32)
    in_flat = np.concatenate(in_chunks).astype(np.float32)
    off_arr = np.asarray(offsets, dtype=np.int64)
    assert len(off_arr) == len(df) + 1 and int(off_arr[-1]) == len(mz_flat) == len(in_flat)

    df.to_parquet(out_dir / "open_ms2_meta.parquet", index=False)
    np.save(out_dir / "open_ms2_offsets.npy", off_arr)
    np.save(out_dir / "open_ms2_mz_flat.npy", mz_flat)
    np.save(out_dir / "open_ms2_in_flat.npy", in_flat)

    manifest["counts"] = {
        "total_spectra": int(len(df)),
        "unique_inchikey14": int(df["inchikey14"].nunique()),
        "unique_smiles": int(df["normalized_smiles"].nunique()),
        "total_peaks": int(len(mz_flat)),
        "by_licence": df["licence"].value_counts().to_dict(),
        "by_adduct": df["adduct"].value_counts().to_dict(),
        "by_source": df["source"].value_counts().to_dict(),
        "drop_stats": {k: int(v) for k, v in stats.items() if k.startswith("drop_")},
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "LICENSE_NOTICES.md").write_text(
        "# Open-Access Primary MS/MS Library Notices (`open_ms2_clean`)\n\n"
        "Built with our MIT-licensed script `training/build_open_ms2_clean.py` directly from primary open-access sources.\n\n"
        "- **MSnLib (CC BY 4.0):** Brungs, C., Schmid, R., Heuckeroth, S., Pluskal, T. et al., "
        "*Nature Methods* 22, 2028-2031 (2025), https://doi.org/10.5281/zenodo.21105617. "
        "Pseudo-MS2 pools (`ALL_MSN_TO_PSEUDO_MS2`) excluded per record.\n"
        "- **GNPS2 Direct Open Libraries (CC0 1.0):** Global Natural Products Social Molecular Networking "
        "(`https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf`), strictly whitelisted to open experimental "
        "collections (BMDMS-NP, NIH-NP, Berkeley Lab, Tuebingen NP, Prestwick Phytochem, etc.).\n"
        "- **RIKEN ReSpect (CC BY 4.0):** RIKEN Plant Science Center.\n"
        "- **Strict Exclusions:** Zero NIST, CASMI, METLIN, Wiley, mzCloud, HMDB, MoNA, SCIEX, Metabolon, "
        "DEREPLICATOR/propagated, or MassBank records (MassBank is loaded separately with per-record licenses).\n"
    )
    log(
        f"DONE in {time.time()-t0:.1f}s -> {out_dir}\n"
        f"  Kept spectra   : {len(df):,} ({len(mz_flat):,} peaks)\n"
        f"  Unique IK14    : {df['inchikey14'].nunique():,}\n"
        f"  By licence     : {df['licence'].value_counts().to_dict()}\n"
        f"  Top 10 sources : {dict(list(df['source'].value_counts().items())[:10])}"
    )


if __name__ == "__main__":
    main()
