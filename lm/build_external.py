"""Build the external SMILES corpus (ChEMBL + PubChem subset) once; output is cached on the Mac and uploaded to VMs.

  python build_external.py --train_parquet /content/work/train.parquet --out /content/ws/ext/external_v1.parquet

Filters (derived from the competition's training molecules): largest fragment only, elements within the train
element set, monoisotopic mass within the train [0.5%, 99.5%] range, <= MAX_TARGET_TOKENS SMILES tokens, RDKit
canonical isomeric SMILES + InChIKey14. Exclusion of validation molecules / dedup vs the core corpus happens later in
prep_data.py (so the rules live in one place).
"""
import argparse
import gzip
import os
import re
import sys
import time
import urllib.request
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAX_TARGET_TOKENS, tokenize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
CHEMBL_DIR = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/"
PUBCHEM_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
PUBCHEM_TOTAL_EST = 122e6

ALLOWED = None
MASS_LO = MASS_HI = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _train_props(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return ExactMolWt(m), sorted({a.GetSymbol() for a in m.GetAtoms()})
    except Exception:
        return None


def _init(allowed, lo, hi):
    global ALLOWED, MASS_LO, MASS_HI
    ALLOWED, MASS_LO, MASS_HI = set(allowed), lo, hi


def _std_filter(smi):
    """-> (canonical smiles, inchikey14, exact mass) or None."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        frags = Chem.GetMolFrags(m, asMols=True)
        if len(frags) > 1:
            m = max(frags, key=lambda f: f.GetNumHeavyAtoms())
        if any(a.GetSymbol() not in ALLOWED or a.GetIsotope() != 0 or a.GetNumRadicalElectrons() != 0
               for a in m.GetAtoms()):
            return None
        mass = ExactMolWt(m)
        if not (MASS_LO <= mass <= MASS_HI):
            return None
        can = Chem.MolToSmiles(m)
        if len(tokenize(can)) > MAX_TARGET_TOKENS:
            return None
        ik = Chem.MolToInchiKey(m)
        if not ik:
            return None
        return can, ik[:14], mass
    except Exception:
        return None


def download(url, dst):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    log(f"downloading {url} ...")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    log(f"  -> {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
    return dst


def run_filter(smiles, procs, init_args, tag):
    t0 = time.time()
    with Pool(procs, initializer=_init, initargs=init_args) as pool:
        res = pool.map(_std_filter, smiles, chunksize=5000)
    df = pd.DataFrame([r for r in res if r], columns=["smiles", "inchikey14", "mass"]).drop_duplicates("inchikey14")
    log(f"{tag}: {len(smiles):,} in -> {len(df):,} pass filters | {time.time() - t0:.0f}s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_parquet", default="/content/work/train.parquet")
    ap.add_argument("--out", default="/content/ws/ext/external_v1.parquet")
    ap.add_argument("--work", default="/content/work/ext")
    ap.add_argument("--pubchem_candidates", type=float, default=14e6, help="lines sampled from PubChem before RDKit")
    ap.add_argument("--pubchem_target", type=float, default=3e6)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 2))
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t00 = time.time()

    # ---- filter ranges from the competition molecules ----
    tr = pq.read_table(a.train_parquet, columns=["normalized_smiles"]).to_pandas()["normalized_smiles"].dropna().unique().tolist()
    with Pool(a.procs) as pool:
        props = [p for p in pool.map(_train_props, tr, chunksize=2000) if p]
    masses = np.array([p[0] for p in props])
    elem_counts = pd.Series([e for p in props for e in p[1]]).value_counts()
    allowed = sorted(elem_counts[elem_counts >= 20].index)          # drop ultra-rare elements
    lo, hi = float(np.percentile(masses, 0.5)), float(np.percentile(masses, 99.5))
    log(f"train molecules {len(props):,} | elements {allowed} | mass range [{lo:.1f}, {hi:.1f}]")
    init_args = (allowed, lo, hi)

    # ---- ChEMBL ----
    listing = urllib.request.urlopen(CHEMBL_DIR).read().decode()
    fname = sorted(set(re.findall(r"chembl_\d+_chemreps\.txt\.gz", listing)))[-1]
    chembl_gz = download(CHEMBL_DIR + fname, work / fname)
    ch = pd.read_csv(chembl_gz, sep="\t", usecols=["canonical_smiles"])["canonical_smiles"].dropna().astype(str).tolist()
    chembl = run_filter(ch, a.procs, init_args, f"ChEMBL {fname}")
    chembl["source"] = "chembl"
    del ch

    # ---- PubChem: deterministic CID-hash subsample, then RDKit filters ----
    pc_gz = download(PUBCHEM_URL, work / "CID-SMILES.gz")
    keep_frac = min(1.0, a.pubchem_candidates / PUBCHEM_TOTAL_EST)
    thr = int(keep_frac * 0xFFFFFFFF)
    cand, n = [], 0
    t0 = time.time()
    with gzip.open(pc_gz, "rt") as f:
        for line in f:
            n += 1
            cid, _, smi = line.partition("\t")
            if zlib.crc32(cid.encode()) > thr:
                continue
            smi = smi.strip()
            if "." in smi or len(smi) > 220:
                continue
            cand.append(smi)
    log(f"PubChem: {n:,} lines -> {len(cand):,} candidates (frac {keep_frac:.3f}) | {time.time() - t0:.0f}s")
    pub = run_filter(cand, a.procs, init_args, "PubChem")
    del cand
    pub = pub[~pub["inchikey14"].isin(set(chembl["inchikey14"]))]
    if len(pub) > a.pubchem_target:
        pub = pub.sample(n=int(a.pubchem_target), random_state=0)
    pub["source"] = "pubchem"

    ext = pd.concat([chembl, pub], ignore_index=True)
    tmp_out = str(a.out) + ".part"
    ext.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, a.out)
    log(f"DONE -> {a.out} | {ext['source'].value_counts().to_dict()} | {os.path.getsize(a.out) / 1e6:.0f} MB | "
        f"total {(time.time() - t00) / 60:.0f} min")


if __name__ == "__main__":
    main()

