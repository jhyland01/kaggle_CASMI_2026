"""Prepare competition spectral arrays + pretrained SMILES LM checkpoint on the Colab VM.

Usage (on the Colab VM):
  python s2s_prep.py --root /content/ws --kernel johnnyhyland/casmi-2026-smiles-lm

Outputs in <root>/s2s_data/:
  train_features.npy, train_ms2_offsets.npy, train_ms2_lengths.npy,
  train_ms2_mzs_flat.npy, train_ms2_intensities_flat.npy, train_targets.parquet,
  test.parquet, sample_submission.csv
And in <root>/lm_ckpt/:
  smiles_lm.pt (downloaded from the Kaggle kernel output if not already present)
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COMPETITION  # noqa: E402

RDLogger.DisableLog("rdApp.*")
if Path("/root/.kaggle/access_token").exists():
    os.environ["KAGGLE_API_TOKEN"] = Path("/root/.kaggle/access_token").read_text().strip()

ELEMENT_MASSES = {
    "H": 1.00782503223, "C": 12.00000000000, "N": 14.00307400443, "O": 15.99491461957, "F": 18.99840316273,
    "Na": 22.9897692820, "P": 30.97376199842, "S": 31.9720711744, "Cl": 34.968852721, "K": 38.9637064864,
    "Ca": 39.962590863, "Br": 78.9183376, "Li": 7.0160034366,
}
ELECTRON_MASS = 0.000548579909065  # Da
FALLBACK_ADDUCT = {True: "[M+H]+", False: "[M-H]-"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_chemical_formula(chem: str) -> float:
    matches = re.findall(r"([A-Z][a-z]?)([0-9]*)", chem)
    if not matches or "".join(m[0] + m[1] for m in matches) != chem:
        raise ValueError(f"Cannot parse chemical formula: {chem!r}")
    mass = 0.0
    for el, count_str in matches:
        if el not in ELEMENT_MASSES:
            raise KeyError(f"Element {el!r} not found in ELEMENT_MASSES.")
        mass += (int(count_str) if count_str else 1) * ELEMENT_MASSES[el]
    return mass


def parse_adduct(adduct_str: str) -> Dict[str, Any]:
    s = adduct_str.strip()
    m = re.match(r"^\[(.*)\]([0-9]*)([+-])$", s)
    if not m:
        raise ValueError(f"Malformed adduct string: {adduct_str!r}")
    core, z_str, sign_str = m.groups()
    z_mag = int(z_str) if z_str else 1
    charge = z_mag if sign_str == "+" else -z_mag
    if core == "Cat":
        return {
            "adduct": s, "adduct_mult": 1, "adduct_charge": charge,
            "adduct_z": z_mag, "adduct_delta_mass": -charge * ELECTRON_MASS,
        }
    m_core = re.match(r"^([0-9]*)M(.*)$", core)
    if not m_core:
        raise ValueError(f"Core does not start with M: {core!r} in {adduct_str!r}")
    mult_str, rest = m_core.groups()
    tokens = re.findall(r"([+-])([0-9]*)([A-Za-z0-9]+)", rest)
    if sum(len(t[0]) + len(t[1]) + len(t[2]) for t in tokens) != len(rest):
        raise ValueError(f"Unparsed trailing characters in {rest!r} from {adduct_str!r}")
    formula_mass = 0.0
    for sign, coeff_str, formula in tokens:
        term = (int(coeff_str) if coeff_str else 1) * parse_chemical_formula(formula)
        formula_mass += term if sign == "+" else -term
    return {
        "adduct": s, "adduct_mult": int(mult_str) if mult_str else 1,
        "adduct_charge": charge, "adduct_z": z_mag,
        "adduct_delta_mass": formula_mass - charge * ELECTRON_MASS,
    }


def _ik14_from_smiles(smi: str):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        ik = Chem.MolToInchiKey(m)
        return ik[:14] if ik else None
    except Exception:
        return None


def featurize_parquet(pq_path: Path, is_train: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    pf = pq.ParquetFile(pq_path)
    names = set(pf.schema_arrow.names)
    base_cols = ["ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "precursor_mz"]
    extra_cols = ["collision_energy_ev", "molecule_id", "spectrum_id", "normalized_smiles", "inchikey14", "ingest_lib"]
    cols = [c for c in base_cols + extra_cols if c in names]
    log(f"reading {pq_path.name} ({cols}) ...")
    tbl = pq.read_table(pq_path, columns=cols).combine_chunks()
    n = len(tbl)

    mzs_col, ints_col = tbl.column("ms2_mzs"), tbl.column("ms2_normalized_intensities")
    lengths = pc.list_value_length(mzs_col).fill_null(0).to_numpy(zero_copy_only=False).astype(np.uint32)
    mzs = pc.list_flatten(mzs_col).to_numpy(zero_copy_only=False).astype(np.float32)
    ints = pc.list_flatten(ints_col).to_numpy(zero_copy_only=False).astype(np.float32)
    assert len(mzs) == len(ints) == int(lengths.sum()), "m/z and intensity lists differ in length"
    offsets = np.zeros(n + 1, dtype=np.uint64)
    np.cumsum(lengths, out=offsets[1:])

    positive = tbl.column("ionization_mode").to_numpy(zero_copy_only=False) == "positive"
    adducts = ["" if a is None else str(a) for a in tbl.column("adduct").to_pylist()]
    cache: Dict[Tuple[str, bool], Dict[str, Any]] = {}
    params = []
    for a, pos in zip(adducts, positive):
        k = (a, bool(pos))
        if k not in cache:
            try:
                cache[k] = parse_adduct(a)
            except (ValueError, KeyError):
                cache[k] = parse_adduct(FALLBACK_ADDUCT[bool(pos)])
        params.append(cache[k])

    mults = np.array([p["adduct_mult"] for p in params], dtype=np.float32)
    charges = np.array([p["adduct_charge"] for p in params], dtype=np.float32)
    zs = np.array([p["adduct_z"] for p in params], dtype=np.float32)
    deltas = np.array([p["adduct_delta_mass"] for p in params], dtype=np.float32)
    ion_modes = positive.astype(np.float32)
    precursors = tbl.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float32)

    ce_means = np.zeros(n, dtype=np.float32)
    if "collision_energy_ev" in tbl.column_names:
        ce_col = tbl.column("collision_energy_ev")
        if pa.types.is_list(ce_col.type) or pa.types.is_large_list(ce_col.type):
            ce_lens = pc.list_value_length(ce_col).fill_null(0).to_numpy(zero_copy_only=False)
            ce_flat = pc.list_flatten(ce_col).to_numpy(zero_copy_only=False).astype(np.float64)
            c_idx = 0
            for row_i, clen in enumerate(ce_lens):
                if clen > 0:
                    val = np.nanmean(ce_flat[c_idx:c_idx + clen])
                    ce_means[row_i] = 0.0 if np.isnan(val) else float(val)
                    c_idx += clen
        else:
            ce_means = ce_col.fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float32)

    calc_neutral_mass = (zs * precursors - deltas) / mults
    features = np.column_stack([
        ion_modes, precursors, ce_means, mults, charges, zs, deltas, calc_neutral_mass
    ]).astype(np.float32)

    meta_cols = [c for c in cols if c not in ("ms2_mzs", "ms2_normalized_intensities")]
    meta = tbl.select(meta_cols).to_pandas()
    if is_train and ("inchikey14" not in meta.columns or meta["inchikey14"].isna().any()):
        log("deriving missing inchikey14 values via RDKit ...")
        uniq_smi = meta["normalized_smiles"].dropna().unique().tolist()
        with Pool(max(1, os.cpu_count() or 4)) as pool:
            iks = pool.map(_ik14_from_smiles, uniq_smi, chunksize=2000)
        ik_map = dict(zip(uniq_smi, iks))
        meta["inchikey14"] = meta["normalized_smiles"].map(ik_map)
    if "collision_energy_ev" not in meta.columns:
        meta["collision_energy_ev"] = ce_means

    log(f"featurized {pq_path.name}: {n:,} rows, {len(mzs):,} peaks in {time.time() - t0:.1f}s")
    return {"features": features, "offsets": offsets, "lengths": lengths, "mzs": mzs, "ints": ints, "meta": meta}


def ensure_lm_ckpt(lm_dir: Path, kernel_slug: str):
    lm_dir.mkdir(parents=True, exist_ok=True)
    target = lm_dir / "smiles_lm.pt"
    if target.exists() and target.stat().st_size > 1_000_000:
        log(f"LM checkpoint already present: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return
    log(f"pulling {kernel_slug} output via kaggle API ...")
    tmp = lm_dir / "kernel_dl"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["kaggle", "kernels", "output", kernel_slug, "-p", str(tmp)], capture_output=True, text=True)
    pts = sorted(glob.glob(str(tmp / "**" / "*.pt"), recursive=True))
    if rc.returncode == 0 and pts:
        import torch
        shutil.move(pts[0], target)
        ck = torch.load(target, map_location="cpu", weights_only=False)
        if "tok_emb.weight" not in ck.get("state_dict", {}):
            log(f"downloaded {target} is legacy format (not SmilesDecoder v3) -> moving aside for Mac fallback")
            shutil.move(target, lm_dir / "smiles_lm_legacy.pt")
        else:
            log(f"downloaded SmilesDecoder v3 {target} from {kernel_slug} ({target.stat().st_size / 1e6:.1f} MB)")
    else:
        log(f"kaggle kernels output returned rc={rc.returncode}: {(rc.stdout + rc.stderr).strip()[-300:]}")
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--kernel", default="johnnyhyland/casmi-2026-smiles-lm")
    ap.add_argument("--skip-lm", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    raw = root / "raw"
    comp = root / "comp"
    out = root / "s2s_data"
    lm_dir = root / "lm_ckpt"
    raw.mkdir(parents=True, exist_ok=True)
    comp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Pull pretrained LM from Kaggle kernel output (if not already uploaded)
    if not a.skip_lm:
        ensure_lm_ckpt(lm_dir, a.kernel)

    # 2. Download competition zip if needed
    done_flag = out / "PREP_DONE"
    if done_flag.exists() and (out / "train_features.npy").exists() and (out / "test.parquet").exists():
        log(f"s2s_data already prepared in {out}")
        return

    comp_zip = raw / f"{COMPETITION}.zip"
    if not comp_zip.exists():
        log(f"downloading competition {COMPETITION} via kaggle API ...")
        subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(raw)], check=True)
        z = next(raw.glob("*.zip"))
        if z != comp_zip:
            shutil.move(z, comp_zip)
        log(f"saved {comp_zip} ({comp_zip.stat().st_size / 1e9:.2f} GB)")

    with zipfile.ZipFile(comp_zip) as zf:
        for fname in ("train.parquet", "test.parquet", "sample_submission.csv"):
            dst = out / fname if fname != "train.parquet" else comp / fname
            if not dst.exists():
                member = next(n for n in zf.namelist() if n.endswith(fname))
                log(f"extracting {member} -> {dst} ...")
                with zf.open(member) as s, open(dst, "wb") as d:
                    shutil.copyfileobj(s, d, 1 << 24)

    # 3. Featurize train.parquet into memory-mappable .npy + train_targets.parquet
    tr = featurize_parquet(comp / "train.parquet", is_train=True)
    np.save(out / "train_features.npy", tr["features"])
    np.save(out / "train_ms2_offsets.npy", tr["offsets"])
    np.save(out / "train_ms2_lengths.npy", tr["lengths"])
    np.save(out / "train_ms2_mzs_flat.npy", tr["mzs"])
    np.save(out / "train_ms2_intensities_flat.npy", tr["ints"])
    tr["meta"].to_parquet(out / "train_targets.parquet", index=False)

    done_flag.write_text("ok")
    log(f"PREP_DONE in {out}")


if __name__ == "__main__":
    main()
