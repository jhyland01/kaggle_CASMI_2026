"""Build the LM corpus once and cache it (raw downloads + tokenised arrays) to the Drive workspace.

Usage (on the Colab VM):  python prep_data.py --root /content/drive/MyDrive/<workspace>
Outputs:
  <root>/raw/<competition>.zip, <root>/raw/coconut_csv_lite-10-2026.zip      (raw downloads, kept for later work)
  <root>/data/lm_v1/lm_data.npz   tokenised train variants + val sets (int16 flat arrays + offsets)
  <root>/data/lm_v1/vocab.json, corpus.parquet, meta.json
Rules are identical to casmi-2026-smiles-lm v2: every enveda-np-examples molecule and every InChIKey14 with
hash < 0.02 is excluded; the LM validation set is hash in [0.04, 0.06).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (COCONUT_URL, COMPETITION, MAX_TARGET_TOKENS, NP_VAL_LIB, SPECIALS, key_hash, tokenize)

RDLogger.DisableLog("rdApp.*")
N_VARIANTS = 8
LM_VAL_LO, LM_VAL_HI = 0.04, 0.06


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def download(raw: Path, work: Path):
    raw.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    comp_zip = raw / f"{COMPETITION}.zip"
    if not comp_zip.exists():
        log("downloading competition data via kaggle API ...")
        subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(work)], check=True)
        z = next(Path(work).glob("*.zip"))
        shutil.copy(z, comp_zip)
        z.unlink()
        log(f"saved {comp_zip} ({comp_zip.stat().st_size / 1e9:.2f} GB)")
    train_pq = work / "train.parquet"
    if not train_pq.exists():
        with zipfile.ZipFile(comp_zip) as zf:
            name = next(n for n in zf.namelist() if n.endswith("train.parquet"))
            with zf.open(name) as src, open(train_pq, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
    coco_zip = raw / os.path.basename(COCONUT_URL)
    if not coco_zip.exists():
        log(f"downloading {COCONUT_URL} ...")
        tmp = work / coco_zip.name
        urllib.request.urlretrieve(COCONUT_URL, tmp)
        shutil.copy(tmp, coco_zip)
        log(f"saved {coco_zip} ({coco_zip.stat().st_size / 1e6:.0f} MB)")
    return train_pq, coco_zip


def _std(smi):
    """COCONUT SMILES -> (RDKit canonical isomeric SMILES of largest fragment, InChIKey14) or None."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        frags = Chem.GetMolFrags(m, asMols=True)
        if len(frags) > 1:
            m = max(frags, key=lambda f: f.GetNumHeavyAtoms())
        return Chem.MolToSmiles(m), Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def _variants(args):
    """canonical (as given) + up to N random SMILES (<= MAX_TARGET_TOKENS tokens)."""
    smi, n = args
    out = [smi]
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None and n > 0:
            seed = int(key_hash(smi) * 0x7FFFFFFE) + 1
            for r in Chem.MolToRandomSmilesVect(m, n, randomSeed=seed):
                if len(tokenize(r)) <= MAX_TARGET_TOKENS:
                    out.append(r)
    except Exception:
        pass
    return out


_VOCAB = None


def _init_vocab(v):
    global _VOCAB
    _VOCAB = v


def _encode_list(strs):
    unk = _VOCAB["<unk>"]
    return [np.array([1] + [_VOCAB.get(t, unk) for t in tokenize(s)] + [2], dtype=np.int16) for s in strs]


RING_TOKENS = [str(i) for i in range(10)] + [f"%{i}" for i in range(10, 100)]
SOURCE_IDS = {"coconut": 0, "train_other": 1, "train_e180": 2, "chembl": 3, "pubchem": 4}


def _var_enc(args):
    """Fast path: canonical + up to n random SMILES, encoded -> (int16 tokens incl. BOS/EOS, int16 lengths).
    The canonical form is always kept (its tokens are in the vocab by construction); random variants containing
    out-of-vocab tokens or > MAX_TARGET_TOKENS tokens are dropped."""
    smi, n = args
    unk = _VOCAB["<unk>"]
    seqs = [[1] + [_VOCAB.get(t, unk) for t in tokenize(smi)] + [2]]
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None and n > 0:
            seed = int(key_hash(smi) * 0x7FFFFFFE) + 1
            for r in Chem.MolToRandomSmilesVect(m, n, randomSeed=seed):
                toks = tokenize(r)
                if len(toks) <= MAX_TARGET_TOKENS:
                    ids = [_VOCAB.get(t, unk) for t in toks]
                    if unk not in ids:
                        seqs.append([1] + ids + [2])
    except Exception:
        pass
    return (np.fromiter((t for s in seqs for t in s), dtype=np.int16),
            np.array([len(s) for s in seqs], dtype=np.int16))


def flat(list_of_lists_of_arrays):
    """[[arr,...] per molecule] -> tok, seq_start, seq_len, mol_var_start, mol_var_count."""
    seqs = [a for group in list_of_lists_of_arrays for a in group]
    lens = np.array([len(a) for a in seqs], dtype=np.int16)
    starts = np.zeros(len(seqs), dtype=np.int64)
    starts[1:] = np.cumsum(lens[:-1].astype(np.int64))
    cnt = np.array([len(g) for g in list_of_lists_of_arrays], dtype=np.int16)
    vstart = np.zeros(len(cnt), dtype=np.int64)
    vstart[1:] = np.cumsum(cnt[:-1].astype(np.int64))
    return np.concatenate(seqs), starts, lens, vstart, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--work", default="/content/work")
    ap.add_argument("--version", default="lm_v1")
    ap.add_argument("--n_variants", type=int, default=N_VARIANTS)
    ap.add_argument("--external", default=None, help="parquet (smiles, inchikey14, source) from build_external.py")
    ap.add_argument("--n_variants_ext", type=int, default=8, help="random SMILES per external molecule")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    root, work = Path(a.root), Path(a.work)
    out = root / "data" / a.version
    if (out / "lm_data.npz").exists():
        log(f"{out / 'lm_data.npz'} already exists - nothing to do")
        return
    t00 = time.time()
    train_pq, coco_zip = download(root / "raw", work)

    df = pq.read_table(train_pq, columns=["inchikey14", "normalized_smiles", "ingest_lib"]).to_pandas()
    df = df.dropna(subset=["inchikey14", "normalized_smiles"])
    np_keys = set(df.loc[df["ingest_lib"] == NP_VAL_LIB, "inchikey14"])
    e180_only = df.groupby("inchikey14")["ingest_lib"].agg(lambda s: bool((s == "enveda-180").all()))
    mols = df.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].reset_index(drop=True)
    mols["source"] = np.where(mols["inchikey14"].map(e180_only).to_numpy(), "train_e180", "train_other")
    h = mols["inchikey14"].map(key_hash)
    excluded = mols["inchikey14"].isin(np_keys) | (h < 0.02)
    EXCLUDED = set(mols.loc[excluded, "inchikey14"])
    np_val = [s for s in mols.loc[mols["inchikey14"].isin(np_keys), "normalized_smiles"]
              if len(tokenize(s)) <= MAX_TARGET_TOKENS]
    log(f"train.parquet: {len(df):,} spectra, {len(mols):,} molecules, excluded {len(EXCLUDED):,}, NP val {len(np_val)}")

    with zipfile.ZipFile(coco_zip) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(name) as f:
            hdr = pd.read_csv(f, nrows=5)
        scol = next(c for c in ["canonical_smiles", "smiles", "SMILES", "Smiles"] if c in hdr.columns)
        with zf.open(name) as f:
            coco_raw = pd.read_csv(f, usecols=[scol])[scol].dropna().astype(str).unique().tolist()
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(_std, coco_raw, chunksize=2000)
    coco = pd.DataFrame([r for r in res if r], columns=["smiles", "inchikey14"]).drop_duplicates("inchikey14")
    n0 = len(coco)
    coco = coco[~coco["inchikey14"].isin(EXCLUDED) & ~coco["inchikey14"].isin(set(mols["inchikey14"]))].copy()
    coco["source"] = "coconut"
    log(f"COCONUT {name}: {len(coco_raw):,} raw -> {n0:,} parsed -> {len(coco):,} new | {time.time() - t0:.0f}s")

    corpus = pd.concat([mols.loc[~excluded, ["inchikey14", "normalized_smiles", "source"]].rename(
        columns={"normalized_smiles": "smiles"}), coco[["inchikey14", "smiles", "source"]]], ignore_index=True)
    corpus["ntok"] = corpus["smiles"].map(lambda s: len(tokenize(s)))
    corpus = corpus[corpus["ntok"] <= MAX_TARGET_TOKENS].reset_index(drop=True)
    assert not (set(corpus["inchikey14"]) & EXCLUDED)
    hh = corpus["inchikey14"].map(key_hash)
    corpus["split"] = np.where((hh >= LM_VAL_LO) & (hh < LM_VAL_HI), "val", "train")
    tr = corpus[corpus["split"] == "train"].reset_index(drop=True)
    va = corpus[corpus["split"] == "val"].reset_index(drop=True)

    arrays = {}
    if a.external:
        if not Path(a.external).exists():
            log(f"{a.external} not found -> building external corpus via build_external.py ...")
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "build_external.py"),
                            "--train_parquet", str(train_pq), "--out", str(a.external),
                            "--work", str(work / "ext")], check=True)
        ext = pd.read_parquet(a.external, columns=["smiles", "inchikey14", "source"]).drop_duplicates("inchikey14")
        n_ext0 = len(ext)
        ext = ext[~ext["inchikey14"].isin(EXCLUDED) & ~ext["inchikey14"].isin(set(corpus["inchikey14"]))]
        eh = ext["inchikey14"].map(key_hash)
        ext = ext[~((eh >= LM_VAL_LO) & (eh < LM_VAL_HI))]  # never train on the LM-val band; val stays core-only (= v5)
        ext = ext[ext["smiles"].map(lambda s: len(tokenize(s))) <= MAX_TARGET_TOKENS].copy()

        from collections import Counter
        core_toks = set(RING_TOKENS[:30])
        for s in pd.concat([tr["smiles"], va["smiles"], mols["normalized_smiles"]]):
            core_toks.update(tokenize(s))
        ext_counts = Counter()
        for s in ext["smiles"]:
            ext_counts.update(tokenize(s))
        allowed_toks = core_toks | {t for t, c in ext_counts.items() if c >= 25}
        ext = ext[ext["smiles"].map(lambda s: all(t in allowed_toks for t in tokenize(s)))].copy()
        ext["split"] = "train"
        log(f"external {a.external}: {n_ext0:,} -> {len(ext):,} new train molecules {ext['source'].value_counts().to_dict()}")
        tr = pd.concat([tr, ext[["inchikey14", "smiles", "source"]]], ignore_index=True)
        corpus = pd.concat([corpus, ext[["inchikey14", "smiles", "source", "split"]]], ignore_index=True)

        vocab = {t: i for i, t in enumerate(SPECIALS + sorted(allowed_toks - set(SPECIALS)))}
        core = {"coconut", "train_other", "train_e180"}
        jobs = [(s, a.n_variants if src in core else a.n_variants_ext) for s, src in zip(tr["smiles"], tr["source"])]
        t0 = time.time()
        with Pool(a.procs, initializer=_init_vocab, initargs=(vocab,)) as pool:
            tr_enc = pool.map(_var_enc, jobs, chunksize=2000)
            va_enc = pool.map(_var_enc, [(s, 1) for s in va["smiles"]], chunksize=1000)
            np_enc = pool.map(_var_enc, [(s, 1) for s in np_val], chunksize=50)
        del jobs
        log(f"variants+encode (fast path): {sum(len(r[1]) for r in tr_enc):,} train seqs for {len(tr_enc):,} molecules "
            f"| {time.time() - t0:.0f}s")
        lens = np.concatenate([r[1] for r in tr_enc])
        cnt = np.array([len(r[1]) for r in tr_enc], dtype=np.int16)
        tok = np.concatenate([r[0] for r in tr_enc])
        del tr_enc
        st = np.zeros(len(lens), dtype=np.int64)
        st[1:] = np.cumsum(lens[:-1].astype(np.int64))
        vs = np.zeros(len(cnt), dtype=np.int64)
        vs[1:] = np.cumsum(cnt[:-1].astype(np.int64))
        arrays.update(train_tok=tok, train_start=st, train_len=lens, train_vstart=vs, train_vcount=cnt,
                      train_source=tr["source"].map(SOURCE_IDS).to_numpy(np.int8))
        for name, enc in (("val", va_enc), ("np", np_enc)):
            canon = [[r[0][:r[1][0]]] for r in enc]
            rand = [[r[0][r[1][0]:r[1][0] + r[1][1]] if len(r[1]) > 1 else r[0][:r[1][0]]] for r in enc]
            for kind, lst in (("canon", canon), ("rand", rand)):
                t, s, l, _, _ = flat(lst)
                arrays.update({f"{name}_{kind}_tok": t, f"{name}_{kind}_start": s, f"{name}_{kind}_len": l})
    else:
        t0 = time.time()
        with Pool(a.procs) as pool:
            tr_var = pool.map(_variants, [(s, a.n_variants) for s in tr["smiles"]], chunksize=1000)
            va_var = pool.map(_variants, [(s, 1) for s in va["smiles"]], chunksize=1000)
            np_var = pool.map(_variants, [(s, 1) for s in np_val], chunksize=50)
        log(f"variants: {sum(map(len, tr_var)):,} train seqs for {len(tr_var):,} molecules | {time.time() - t0:.0f}s")

        tok_set = set()
        for group in (tr_var, va_var, np_var):
            for g in group:
                for s in g:
                    tok_set.update(tokenize(s))
        for s in mols["normalized_smiles"]:
            tok_set.update(tokenize(s))
        vocab = {t: i for i, t in enumerate(SPECIALS + sorted(tok_set - set(SPECIALS)))}

        t0 = time.time()
        with Pool(a.procs, initializer=_init_vocab, initargs=(vocab,)) as pool:
            tr_enc = pool.map(_encode_list, tr_var, chunksize=1000)
            va_enc = pool.map(_encode_list, va_var, chunksize=1000)
            np_enc = pool.map(_encode_list, np_var, chunksize=50)
        log(f"encoded | {time.time() - t0:.0f}s")

        tok, st, ln, vs, vc = flat(tr_enc)
        arrays.update(train_tok=tok, train_start=st, train_len=ln, train_vstart=vs, train_vcount=vc,
                      train_source=tr["source"].map({"coconut": 0, "train_other": 1, "train_e180": 2}).to_numpy(np.int8))
        for name, enc in (("val", va_enc), ("np", np_enc)):
            canon = [[g[0]] for g in enc]
            rand = [[g[1] if len(g) > 1 else g[0]] for g in enc]
            for kind, lst in (("canon", canon), ("rand", rand)):
                t, s, l, _, _ = flat(lst)
                arrays.update({f"{name}_{kind}_tok": t, f"{name}_{kind}_start": s, f"{name}_{kind}_len": l})

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "lm_data.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out / "lm_data.npz")
    json.dump(vocab, open(out / "vocab.json", "w"))
    corpus.drop(columns=["ntok"], errors="ignore").to_parquet(out / "corpus.parquet", index=False)
    meta = {
        "coconut_file": name, "n_train_mols": len(tr), "n_val_mols": len(va), "n_np_val": len(np_val),
        "n_train_seqs": int(len(arrays["train_len"])), "n_train_tokens": int(len(arrays["train_tok"])),
        "vocab_size": len(vocab), "sources": tr["source"].value_counts().to_dict(),
        "excluded_rule": "enveda-np-examples molecules + md5(inchikey14) hash < 0.02 (also removed from COCONUT)",
        "lm_val_rule": f"hash in [{LM_VAL_LO}, {LM_VAL_HI})", "n_variants": a.n_variants,
        "n_variants_ext": a.n_variants_ext if a.external else None,
    }
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    log(f"DONE -> {out} | {json.dumps(meta)} | total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
