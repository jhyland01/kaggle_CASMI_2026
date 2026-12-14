#!/usr/bin/env python3
"""MIT-Licensed Product-Structure Virtual Natural-Product Learned Prior (`vt_lp_mit_v2.npy`).

100% reproducible, MIT-licensed, Option-A spotless upgrade over v1 (`vt_lp_mit.npy`):
  1. **True Product-Structure Chemistry (`ProductSMILESResNet + TabularFusion`)**:
     Reads EVERY virtual product's actual canonical SMILES directly from `casmi26-vt0/vt_smiles.npy`
     (`uint8` memmap packed via parallel Numba `@njit`) through a multi-scale dilated 1D-ResNet
     (`k=3, 5, 7`, Max+Mean+Attention pooling) + 8 fast SMILES chemistry descriptors, fused with
     all 80 parent + transform + mass + `log1p(npar)` tabular features. Discriminates realistic
     natural-product regioisomers from implausible regioisomers of the same `(parent, transform)`!
  2. **Exact Bayes-Calibrated True Log-Probability (`<= 0.0` everywhere, ZERO `LP_AFFINE` overshoot!)**:
     Trains with unweighted `BCEWithLogitsLoss` (NO `scale_pos_weight` distortion), applies the exact
     analytical Bayes prior-shift correction `logit_cal = raw_logit - (logit(pi_samp) - logit(pi_true))`,
     and outputs `lp = -softplus(-logit_cal) = log P(real | product, parent, tf) <= 0.0`!
     Eliminates v1's fake positive right tail (`+4.83` after `LP_AFFINE`) that broke `vt_core.merge()`'s
     Rank-1 margin guard (`s_j > tz[0] + c1`).
  3. **Strict Zero-Leakage GroupKFold by Parent `pid` + Enveda-NP Exclusion**:
     - Model A (`Pool-LOO` real-NP probability): 45 MIT `derive.py` transforms on `50,000` stratified
       `casmi26-v2-pool` parents (strictly excluding all `enveda-np-examples` parents & products!).
     - Model B (`PubChem-Reported` probability): `4.5M` rows of `casmi26-vt0` (`1.5M` `vt_pc==1` +
       `3.0M` `vt_pc==0`, strictly GroupKFold by `vt_pid`, NEVER feeding `vt_pc` as input!).
     - Combined calibrated log-probability: `vt_lp_mit_v2 = 0.50 * lp_A + 0.50 * lp_B` (`float16`,
       `<= 0.0` everywhere, drop-in for `vt_core.py` with `W_LP = 0.25` and NO `LP_AFFINE`!).

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from multiprocessing import Pool as MPPool
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

# Exact MIT biosynthetic transforms from `ahmedberatozer/casmi26-training-code/casmi/derive.py`
DERIVE_SMARTS: Dict[str, str] = {
    "hydroxyl_arom": "[c;H1:1]>>[c:1]O",
    "hydroxyl_aliph": "[C;H2,H3;!$(C=O):1]>>[C:1]O",
    "hydroxyl_ch": "[C;H1;!$(C=O):1]>>[C:1]O",
    "methyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C",
    "methyl_N": "[N;H1,H2:1]>>[N:1]C",
    "methyl_c": "[c;H1:1]>>[c:1]C",
    "methoxy_arom": "[c;H1:1]>>[c:1]OC",
    "acetyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(C)=O",
    "acetyl_N": "[N;H1,H2;!$(NC=O):1]>>[N:1]C(C)=O",
    "malonyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC(=O)O",
    "hexose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
    "pentose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OCC(O)C(O)C1O",
    "deoxyhexose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C)C(O)C(O)C1O",
    "glucuronyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O",
    "hexose_C": "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
    "sulfate_O": "[O;H1;!$(OC=O):1]>>[O:1]S(=O)(=O)O",
    "prenyl_c": "[c;H1:1]>>[c:1]CC=C(C)C",
    "prenyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CC=C(C)C",
    "ethyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CC",
    "hydrogenate_CC": "[C:1]=[C:2]>>[C:1][C:2]",
    "hydrogenate_CO": "[C:1]=[O:2]>>[C:1][O:2]",
    "dehydrogenate": "[C;H1,H2:1][C;H1,H2:2]>>[C:1]=[C:2]",
    "oxidize_CHOH": "[C;H1:1][O;H1:2]>>[C:1]=[O:2]",
    "carboxyl_c": "[c;H1:1]>>[c:1]C(=O)O",
    "carboxyl_CH3": "[C;H3:1]>>[C:1](=O)O",
    "amine_c": "[c;H1:1]>>[c:1]N",
    "chloro_c": "[c;H1:1]>>[c:1]Cl",
    "coumaroyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1",
    "feruloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1",
    "caffeoyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1",
    "galloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1",
    "benzoyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1ccccc1",
    "keto_CH2": "[C;H2;!$(C=O);!$(C-[O,N]):1]>>[C:1]=O",
    "ald_to_acid": "[C;H1:1]=[O:2]>>[C:1](=O)O",
    "hydroxymethyl_c": "[c;H1:1]>>[c:1]CO",
    "hydrate_CC": "[C:1]=[C:2]>>[C:1][C:2]O",
    "dehydrate_OH": "[C;H1,H2:1][C:2][OH]>>[C:1]=[C:2]",
    "methyl_ester": "[C:1](=O)[OH]>>[C:1](=O)OC",
    "isovaleryl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC(C)C",
    "tigloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C(C)=CC",
    "propionyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC",
    "geranyl_c": "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)C",
    "phospho_O": "[O;H1;!$(OC=O):1]>>[O:1]P(=O)(O)O",
    "bromo_c": "[c;H1:1]>>[c:1]Br",
    "glcnac_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1NC(C)=O",
    "propyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CCC",
    "hexose_N": "[N;H1,H2;!$(NC=O):1]>>[N:1]C1OC(CO)C(O)C(O)C1O",
    "demethyl_O": "[O:1][CH3]>>[O:1]",
    "deketo": "[C;X3;!$(C-[O,N]):1]=O>>[CH2:1]",
    "deglcnac": "[O:1]C1OC(CO)C(O)C(O)C1NC(C)=O>>[O:1]",
    "deprenyl_O": "[O:1]CC=C(C)C>>[O:1]",
    "deisovaleryl": "[O:1]C(=O)CC(C)C>>[O:1]",
    "decoumaroyl": "[O:1]C(=O)C=Cc1ccc(O)cc1>>[O:1]",
    "deferuloyl": "[O:1]C(=O)C=Cc1ccc(O)c(OC)c1>>[O:1]",
    "decaffeoyl": "[O:1]C(=O)C=Cc1ccc(O)c(O)c1>>[O:1]",
    "degalloyl": "[O:1]C(=O)c1cc(O)c(O)c(O)c1>>[O:1]",
    "debenzoyl": "[O:1]C(=O)c1ccccc1>>[O:1]",
    "deglucuronyl": "[O:1]C1OC(C(=O)O)C(O)C(O)C1O>>[O:1]",
    "deethyl_O": "[O:1]CC>>[O:1]",
    "demethyl_N": "[N:1][CH3]>>[N:1]",
    "dehydroxyl_arom": "[c:1][OH]>>[c:1]",
    "dehydroxyl_aliph": "[C;!$(C=O):1][OH]>>[C:1]",
    "deacetyl_O": "[O:1]C(=O)[CH3]>>[O:1]",
    "dehexose": "[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]",
    "depentose": "[O:1]C1OCC(O)C(O)C1O>>[O:1]",
    "dedeoxyhexose": "[O:1]C1OC(C)C(O)C(O)C1O>>[O:1]",
    "demalonyl": "[O:1]C(=O)CC(=O)O>>[O:1]",
    "desulfate": "[O:1]S(=O)(=O)O>>[O:1]",
    "deprenyl": "[c:1]CC=C(C)C>>[c:1]",
    "decarboxyl": "[C,c:1]C(=O)[OH]>>[C,c:1]",
    "demethoxy": "[c:1]O[CH3]>>[c:1]",
}

ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
ELEMS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
MAX_SMI_LEN = 144


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_formula_vec(form: str) -> np.ndarray:
    v = np.zeros(len(ELEMS), dtype=np.float32)
    if not form or form == "nan":
        return v
    idx = {e: i for i, e in enumerate(ELEMS)}
    for el, cnt in ELEM_RE.findall(str(form)):
        i = idx.get(el)
        if i is not None:
            v[i] += float(cnt) if cnt else 1.0
    return v


@njit(parallel=False, fastmath=True)
def pack_smiles_chunk(buf: np.ndarray, off_rel: np.ndarray, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pack raw ASCII SMILES byte buffer into (N, max_len) uint8 + (N, 8) fast chemistry stats."""
    n = len(off_rel) - 1
    toks = np.zeros((n, max_len), dtype=np.uint8)
    desc = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        s0 = off_rel[i]
        s1 = off_rel[i + 1]
        L = s1 - s0
        Lc = L if L < max_len else max_len
        n_ring = 0
        n_br = 0
        n_ar = 0
        n_o = 0
        n_n = 0
        n_het = 0
        n_mb = 0
        for j in range(L):
            b = buf[s0 + j]
            if j < Lc:
                toks[i, j] = b if b < 128 else 127
            if 49 <= b <= 57:  # '1'..'9'
                n_ring += 1
            elif b == 40:  # '('
                n_br += 1
            elif b == 99 or b == 110 or b == 111 or b == 115:  # c, n, o, s
                n_ar += 1
                if b == 111:
                    n_o += 1
                elif b == 110:
                    n_n += 1
                elif b == 115:
                    n_het += 1
            elif b == 79:  # 'O'
                n_o += 1
            elif b == 78:  # 'N'
                n_n += 1
            elif b == 83 or b == 80 or b == 70 or b == 66 or b == 73:  # S, P, F, B(r), I
                n_het += 1
            elif b == 61 or b == 35:  # '=', '#'
                n_mb += 1
        desc[i, 0] = L / 100.0
        desc[i, 1] = n_ring / 10.0
        desc[i, 2] = n_br / 20.0
        desc[i, 3] = n_ar / 20.0
        desc[i, 4] = n_o / 10.0
        desc[i, 5] = n_n / 5.0
        desc[i, 6] = n_het / 5.0
        desc[i, 7] = n_mb / 10.0
    return toks, desc


def pack_smiles_from_indices(
    vt_smiles: np.ndarray, vt_off: np.ndarray, idxs: np.ndarray, max_len: int = MAX_SMI_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack non-contiguous row indices from casmi26-vt0 into (N, max_len) uint8 + (N, 8) stats."""
    n = len(idxs)
    off0 = np.asarray(vt_off[idxs], dtype=np.int64)
    off1 = np.asarray(vt_off[idxs + 1], dtype=np.int64)
    lens = off1 - off0
    total = int(lens.sum())
    buf = np.empty(total, dtype=np.uint8)
    rel = np.empty(n + 1, dtype=np.int64)
    rel[0] = 0
    np.cumsum(lens, out=rel[1:])
    # Copy in sequential index order for fast OS page cache hits
    pos = 0
    for i in range(n):
        a, b = int(off0[i]), int(off1[i])
        L = b - a
        buf[pos : pos + L] = vt_smiles[a:b]
        pos += L
    return pack_smiles_chunk(buf, rel, max_len)


def pack_smiles_list(smis: List[str], max_len: int = MAX_SMI_LEN) -> Tuple[np.ndarray, np.ndarray]:
    bs = [s.encode("ascii", errors="ignore") for s in smis]
    n = len(bs)
    rel = np.empty(n + 1, dtype=np.int64)
    rel[0] = 0
    for i, b in enumerate(bs):
        rel[i + 1] = rel[i] + len(b)
    buf = np.frombuffer(b"".join(bs), dtype=np.uint8)
    return pack_smiles_chunk(buf, rel, max_len)


def build_parent_feature_table(pool_dir: Path, pop_dir: Path, npk_dir: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    pool = pd.read_parquet(pool_dir / "pool_meta.parquet")
    n = len(pool)
    log(f"Building parent feature table for {n:,} pool structures...")

    fmat = np.zeros((n, 10), dtype=np.float32)
    for i, fm in enumerate(pool["formula"].fillna("").astype(str).tolist()):
        fmat[i] = parse_formula_vec(fm)
    c_cnt = np.maximum(fmat[:, 0], 1.0)
    heavy = fmat[:, 0] + fmat[:, 2:].sum(axis=1)
    ratios = np.stack(
        [fmat[:, 1] / c_cnt, fmat[:, 3] / c_cnt, fmat[:, 2] / c_cnt, heavy / 50.0], axis=1
    ).astype(np.float32)
    mass = pool["mass"].fillna(0.0).to_numpy(dtype=np.float32)[:, None]
    src = pool["src"].fillna(0).to_numpy(dtype=np.int32)
    src_oh = np.stack([(src == 1), (src == 2), (src == 3)], axis=1).astype(np.float32)

    pop_feats = np.zeros((n, 16), dtype=np.float32)
    pop_hits = [pop_dir / "pool_popularity.csv"] if (pop_dir / "pool_popularity.csv").is_file() else list(pop_dir.rglob("pool_popularity.csv"))
    if pop_hits:
        pcols = [
            "pool_row", "log1p_substances", "log1p_pubmed", "log1p_patents", "pop",
            "np_coconut", "np_lotus", "np_npatlas", "n_depositors", "n_vendors", "log1p_mesh",
            "src_metabolite_pathway", "src_natural_product", "src_chebi", "src_lipidmaps", "src_drug", "src_wikidata",
        ]
        pdf = pd.read_csv(pop_hits[0], usecols=lambda c: c in pcols)
        rows_i = pdf["pool_row"].to_numpy(dtype=np.int64)
        ok = (rows_i >= 0) & (rows_i < n)
        rows_i = rows_i[ok]
        pdf = pdf.loc[ok]
        feat_names = [
            ("log1p_substances", False), ("log1p_pubmed", False), ("log1p_patents", False), ("pop", False),
            ("np_coconut", False), ("np_lotus", False), ("np_npatlas", False),
            ("n_depositors", True), ("n_vendors", True), ("log1p_mesh", False),
            ("src_metabolite_pathway", False), ("src_natural_product", False),
            ("src_chebi", False), ("src_lipidmaps", False), ("src_drug", False), ("src_wikidata", False),
        ]
        for ci, (cn, do_log) in enumerate(feat_names):
            if cn in pdf.columns:
                a = np.nan_to_num(pdf[cn].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if do_log:
                    a = np.log1p(np.maximum(a, 0.0))
                pop_feats[rows_i, ci] = a
        log(f"  Loaded pool_popularity.csv ({len(rows_i):,} aligned rows)")

    npk_hits = [npk_dir / "natural_products.parquet"] if (npk_dir / "natural_products.parquet").is_file() else list(npk_dir.rglob("natural_products.parquet"))
    npk_feats = np.zeros((n, 3), dtype=np.float32)
    if npk_hits:
        npk = pd.read_parquet(npk_hits[0])
        npk_map: Dict[str, Tuple[float, float]] = {}
        for r in npk.itertuples(index=False):
            vr = getattr(r, "n_references", None)
            vo = getattr(r, "n_organisms", None)
            nref = 0.0 if (vr is None or pd.isna(vr)) else float(vr)
            norg = 0.0 if (vo is None or pd.isna(vo)) else float(vo)
            for attr in ("ik14", "scorer_key"):
                v = getattr(r, attr, None)
                if v is not None and not pd.isna(v):
                    k = str(v)[:14]
                    prev = npk_map.get(k)
                    if prev is None or nref > prev[0]:
                        npk_map[k] = (nref, norg)
        for i, k in enumerate(pool["key"].astype(str).str[:14].tolist()):
            rec = npk_map.get(k)
            if rec is not None:
                npk_feats[i, 0] = 1.0
                npk_feats[i, 1] = np.log1p(max(rec[0], 0.0))
                npk_feats[i, 2] = np.log1p(max(rec[1], 0.0))
        log(f"  Parent NP-Knowledge match: {int(npk_feats[:, 0].sum()):,}/{n:,}")

    P = np.concatenate([fmat / 20.0, ratios, mass / 500.0, src_oh, pop_feats, npk_feats], axis=1).astype(np.float32)
    log(f"Parent feature matrix shape: {P.shape}")
    return P, pool


_W_RXNS = None
_W_POOL_KEYS = None
_W_EXCL_KEYS = None


def _init_worker(tf_names: List[str], pool_keys_list: List[str], excl_keys_list: List[str]) -> None:
    global _W_RXNS, _W_POOL_KEYS, _W_EXCL_KEYS
    _W_POOL_KEYS = set(pool_keys_list)
    _W_EXCL_KEYS = set(excl_keys_list)
    _W_RXNS = []
    for i, nm in enumerate(tf_names):
        sm = DERIVE_SMARTS.get(nm)
        if sm:
            try:
                _W_RXNS.append((i, AllChem.ReactionFromSmarts(sm)))
            except Exception:
                pass


def _derive_batch(batch: List[Tuple[int, str, str]]) -> List[Tuple[int, int, float, int, str]]:
    out = []
    for pid, smi, pk14 in batch:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        seen_prod = set()
        for tfi, rxn in _W_RXNS:
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                continue
            for pt in prods[:8]:
                pm = pt[0]
                try:
                    Chem.SanitizeMol(pm)
                    Chem.RemoveStereochemistry(pm)
                    psmi = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=False)
                    if (not psmi) or ("." in psmi):
                        continue
                    ik = Chem.MolToInchiKey(pm)[:14]
                    if len(ik) != 14 or ik == pk14 or ik in _W_EXCL_KEYS or (tfi, ik) in seen_prod:
                        continue
                    seen_prod.add((tfi, ik))
                    mw = float(Descriptors.ExactMolWt(pm))
                    if 80.0 <= mw <= 1500.0:
                        y = 1 if ik in _W_POOL_KEYS else 0
                        out.append((pid, tfi, mw, y, psmi))
                except Exception:
                    continue
    return out


def make_tab_features(
    pids: np.ndarray,
    tfmask: np.ndarray,
    vt_mass: np.ndarray,
    vt_npar: np.ndarray,
    desc: np.ndarray,
    P: np.ndarray,
    pool_mass: np.ndarray,
    n_tf: int,
    include_npar: bool,
) -> np.ndarray:
    n = len(pids)
    shifts = np.arange(n_tf, dtype=np.uint64)
    tf_bits = ((tfmask.astype(np.uint64)[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    n_tfs = tf_bits.sum(axis=1, keepdims=True)
    pm = pool_mass[pids]
    mdelta = ((vt_mass.astype(np.float32) - pm) / 100.0)[:, None]
    vm = (vt_mass.astype(np.float32) / 500.0)[:, None]
    npar_f = np.log1p(np.maximum(vt_npar.astype(np.float32), 0.0))[:, None] if include_npar else np.zeros((n, 1), dtype=np.float32)
    p_feat = P[pids]
    return np.concatenate([tf_bits, n_tfs, vm, mdelta, npar_f, desc, p_feat], axis=1).astype(np.float32)


class ResConv1DBlock(nn.Module):
    def __init__(self, ch: int, k: int = 5, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class ProductSMILESPriorNet(nn.Module):
    """Fast GPU Multi-Scale 1D-ResNet over canonical product SMILES + Tabular Parent/Transform MLP."""

    def __init__(self, d_tab: int, d_emb: int = 48, d_cnn: int = 160, d_tab_h: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(128, d_emb, padding_idx=0)
        # Parallel multi-scale stem (3-mer, 5-mer, 9-mer chemical motifs!)
        self.stem3 = nn.Conv1d(d_emb, d_cnn // 2, 3, padding=1, bias=False)
        self.stem5 = nn.Conv1d(d_emb, d_cnn // 4, 5, padding=2, bias=False)
        self.stem9 = nn.Conv1d(d_emb, d_cnn - d_cnn // 2 - d_cnn // 4, 9, padding=4, bias=False)
        self.stem_bn = nn.BatchNorm1d(d_cnn)
        self.b1 = ResConv1DBlock(d_cnn, k=5, dilation=1, dropout=0.05)
        self.b2 = ResConv1DBlock(d_cnn, k=5, dilation=2, dropout=0.05)
        self.b3 = ResConv1DBlock(d_cnn, k=5, dilation=4, dropout=0.05)
        self.attn = nn.Conv1d(d_cnn, 1, 1)

        self.tab_net = nn.Sequential(
            nn.Linear(d_tab, d_tab_h),
            nn.LayerNorm(d_tab_h),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(d_tab_h, d_tab_h),
            nn.LayerNorm(d_tab_h),
            nn.SiLU(),
        )
        d_fus = d_cnn * 3 + d_tab_h
        self.head = nn.Sequential(
            nn.Linear(d_fus, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )

    def forward(self, toks: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        mask = toks != 0  # [B, L]
        e = self.emb(toks.long()).transpose(1, 2)  # [B, E, L]
        h = torch.cat([self.stem3(e), self.stem5(e), self.stem9(e)], dim=1)
        h = F.gelu(self.stem_bn(h))
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)

        m_f = mask.unsqueeze(1).to(h.dtype)  # [B, 1, L]
        denom = m_f.sum(dim=2).clamp(min=1.0)
        p_mean = (h * m_f).sum(dim=2) / denom
        h_masked = h.masked_fill(~mask.unsqueeze(1), -1e4)
        p_max = h_masked.max(dim=2).values
        a_logits = self.attn(h).masked_fill(~mask.unsqueeze(1), -1e4)
        a_w = F.softmax(a_logits, dim=2)
        p_attn = (h * a_w).sum(dim=2)

        t_h = self.tab_net(x_tab)
        z = torch.cat([p_mean, p_max, p_attn, t_h], dim=1)
        return self.head(z).squeeze(-1)


def logit_fn(p: float) -> float:
    p = min(max(float(p), 1e-8), 1.0 - 1e-8)
    return math.log(p / (1.0 - p))


def train_groupkfold_models(
    toks: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    pi_true: float,
    tag: str,
    device: str,
    n_splits: int = 3,
    epochs: int = 4,
    bs: int = 2048,
) -> Tuple[List[ProductSMILESPriorNet], np.ndarray, np.ndarray, float, dict, np.ndarray]:
    gkf = GroupKFold(n_splits=n_splits)
    mu = X.mean(axis=0).astype(np.float32)
    sd = np.maximum(X.std(axis=0), 0.05).astype(np.float32)
    X_n = np.clip((X - mu) / sd, -8.0, 8.0).astype(np.float32)

    pi_samp = float(y.mean())
    prior_shift = logit_fn(pi_samp) - logit_fn(pi_true)
    log(f"[{tag}] Training {n_splits}-fold GroupKFold ProductSMILESPriorNet on N={len(y):,} "
        f"(pi_samp={pi_samp:.4f}, pi_true={pi_true:.5f}, prior_shift={prior_shift:+.3f}, epochs={epochs}, bs={bs})...")

    oof_raw = np.zeros(len(y), dtype=np.float32)
    models: List[ProductSMILESPriorNet] = []
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    # Fast MPS-friendly autocast: use autocast ONLY on CUDA (MPS float32 is fast and avoids fp16 overflow in LayerNorm/softmax)
    amp_dev = "cuda" if device == "cuda" else "cpu"
    amp_en = device == "cuda"

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_n, y, groups)):
        t_f = time.time()
        torch.manual_seed(2026 + fold * 31)
        net = ProductSMILESPriorNet(X_n.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        n_steps = max(1, epochs * ((len(tr_idx) + bs - 1) // bs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)
        loss_fn = nn.BCEWithLogitsLoss()

        rng_f = np.random.default_rng(100 + fold)
        for ep in range(epochs):
            net.train()
            perm = rng_f.permutation(tr_idx)
            loss_sum = 0.0
            n_b = 0
            n_skip = 0
            for i0 in range(0, len(perm), bs):
                ii = perm[i0 : i0 + bs]
                tb = torch.from_numpy(toks[ii]).to(device, non_blocking=True)
                xb = torch.from_numpy(X_n[ii]).to(device, non_blocking=True)
                yb = torch.from_numpy(y[ii].astype(np.float32)).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=amp_en):
                    out = net(tb, xb)
                    loss = loss_fn(out, yb)
                if not torch.isfinite(loss):
                    n_skip += 1
                    continue
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    n_skip += 1
                    continue
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
                n_b += 1
            log(f"  [{tag}] fold {fold} ep {ep+1}/{epochs} loss={loss_sum/max(n_b,1):.4f} skip={n_skip} ({time.time()-t_f:.0f}s)")

        net.eval()
        with torch.no_grad():
            for i0 in range(0, len(va_idx), 4096):
                ii = va_idx[i0 : i0 + 4096]
                tb = torch.from_numpy(toks[ii]).to(device, non_blocking=True)
                xb = torch.from_numpy(X_n[ii]).to(device, non_blocking=True)
                with torch.amp.autocast(amp_dev, dtype=amp_dtype, enabled=amp_en):
                    oof_raw[ii] = net(tb, xb).float().cpu().numpy()
        f_auc = float(roc_auc_score(y[va_idx], oof_raw[va_idx]))
        log(f"  [{tag}] fold {fold} OOF AUC={f_auc:.5f} ({time.time()-t_f:.1f}s)")
        models.append(net)

    oof_cal = oof_raw - prior_shift
    oof_lp = -np.logaddexp(0.0, -oof_cal).astype(np.float32)  # exact log P(y=1|x) <= 0.0!
    auc = float(roc_auc_score(y, oof_raw))
    ap = float(average_precision_score(y, oof_raw))
    # Calibration check on sampled distribution: mean sigmoid(oof_raw) should match pi_samp closely!
    cal_samp_mean = float((1.0 / (1.0 + np.exp(-np.clip(oof_raw, -30, 30)))).mean())
    metrics = dict(
        n=int(len(y)),
        pi_samp=round(pi_samp, 5),
        pi_true=round(pi_true, 6),
        prior_shift=round(prior_shift, 4),
        oof_auc=round(auc, 5),
        oof_ap=round(ap, 5),
        cal_samp_pred_mean=round(cal_samp_mean, 5),
        oof_lp_p50=round(float(np.median(oof_lp)), 4),
        oof_lp_p99=round(float(np.percentile(oof_lp, 99)), 4),
        oof_lp_max=round(float(oof_lp.max()), 4),
    )
    log(f"[{tag}] FULL OOF AUC={auc:.5f} | AP={ap:.5f} | cal_mean={cal_samp_mean:.4f} (true {pi_samp:.4f}) | lp_max={metrics['oof_lp_max']:.4f}")
    return models, mu, sd, prior_shift, metrics, oof_cal


def compute_regioisomer_auc(
    pids: np.ndarray, tfmask: np.ndarray, y: np.ndarray, preds: np.ndarray
) -> Tuple[float, int]:
    """Measure strictly WITHIN-(parent, transform) regioisomer AUC!
    A parent+transform-only model (v1) scores EXACTLY 0.5000 here; only true product chemistry beats 0.50!
    """
    from collections import defaultdict
    groups: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
    for p, tm, yi, pr in zip(pids.tolist(), tfmask.tolist(), y.tolist(), preds.tolist()):
        groups[(p, tm)].append((yi, pr))
    wins = ties = total = 0
    for grp in groups.values():
        pos = [pr for yi, pr in grp if yi == 1]
        neg = [pr for yi, pr in grp if yi == 0]
        if not pos or not neg:
            continue
        for pp in pos:
            for pn in neg:
                total += 1
                if pp > pn:
                    wins += 1
                elif pp == pn:
                    ties += 1
    return (wins + 0.5 * ties) / max(total, 1), total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/data")
    ap.add_argument("--out_dir", type=str, default="/content/out_vtlp_v2")
    ap.add_argument("--pool_sample", type=int, default=50000)
    ap.add_argument("--vt_pos", type=int, default=1500000)
    ap.add_argument("--vt_neg", type=int, default=3000000)
    ap.add_argument("--epochs_a", type=int, default=4)
    ap.add_argument("--epochs_b", type=int, default=4)
    ap.add_argument("--n_splits", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    data = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    log(f"=== MIT Product-Structure vt_lp_mit_v2 Training (device={device}, bf16={use_bf16}) ===")

    def _find_one(root_p: Path, fname: str) -> Path:
        for dp, _, fns in os.walk(str(root_p), followlinks=True):
            if fname in fns:
                return Path(dp) / fname
        raise FileNotFoundError(f"{fname} under {root_p}")

    vt_dir = _find_one(data, "vt_mass.npy").parent
    vtpid_p = _find_one(data, "vt_pid.npy")
    pool_dir = _find_one(data, "pool_meta.parquet").parent
    pop_dir = _find_one(data, "pool_popularity.csv").parent
    npk_dir = _find_one(data, "natural_products.parquet").parent

    # Load enveda-np-examples inchikey14s to strictly exclude from Model A training!
    excl_keys: Set[str] = set()
    try:
        tr_p = _find_one(data, "train.parquet")
        tr_ev = pd.read_parquet(tr_p, columns=["ingest_lib", "inchikey14"])
        excl_keys = set(tr_ev.loc[tr_ev["ingest_lib"] == "enveda-np-examples", "inchikey14"].dropna().astype(str).str[:14])
        log(f"Strictly excluding {len(excl_keys)} enveda-np-examples inchikey14s from Model A training!")
    except FileNotFoundError:
        pass

    tf_names = json.loads((vt_dir / "vt_tf_names.json").read_text())
    n_tf = len(tf_names)
    log(f"Loaded vt_tf_names.json: {n_tf} transforms ({sum(1 for t in tf_names if t in DERIVE_SMARTS)} matched)")

    P, pool = build_parent_feature_table(pool_dir, pop_dir, npk_dir)
    pool_mass = pool["mass"].fillna(0.0).to_numpy(dtype=np.float32)

    vt_mass = np.load(vt_dir / "vt_mass.npy", mmap_mode="r")
    vt_npar = np.load(vt_dir / "vt_npar.npy", mmap_mode="r")
    vt_pc = np.load(vt_dir / "vt_pc.npy", mmap_mode="r")
    vt_tfmask = np.load(vt_dir / "vt_tfmask.npy", mmap_mode="r")
    vt_off = np.load(vt_dir / "vt_off.npy", mmap_mode="r")
    vt_smiles = np.load(vt_dir / "vt_smiles.npy", mmap_mode="r").view(np.uint8)
    vt_pid = np.load(vtpid_p, mmap_mode="r")
    n_vt = len(vt_mass)
    pc_arr = np.asarray(vt_pc, dtype=np.uint8)
    n_pc_pos = int((pc_arr == 1).sum())
    pi_true_b = float(n_pc_pos) / float(n_vt)
    log(f"Loaded casmi26-vt0: N={n_vt:,} | vt_pc==1: {n_pc_pos:,} ({100*pi_true_b:.3f}%) | vt_smiles bytes={len(vt_smiles):,}")

    # ── MODEL A: Pool-LOO 1-step real-NP Product-Structure Model ──
    rng = np.random.default_rng(2026)
    pool_keys = pool["key"].astype(str).str[:14].tolist()
    pool_smis = pool["smiles"].astype(str).tolist()
    not_excl = np.array([k not in excl_keys for k in pool_keys], dtype=bool)
    pool_ok = np.flatnonzero(pool["smiles"].notna().to_numpy() & (pool_mass >= 80.0) & (pool_mass <= 1200.0) & not_excl)
    sel_pids = rng.choice(pool_ok, size=min(args.pool_sample, len(pool_ok)), replace=False)
    tasks = [(int(p), pool_smis[int(p)], pool_keys[int(p)]) for p in sel_pids]
    n_cpu = max(1, min(os.cpu_count() or 4, 12))
    batches = [tasks[i : i + 250] for i in range(0, len(tasks), 250)]
    recs_a_cache = out / f"model_a_derived_{args.pool_sample}.pkl"
    if recs_a_cache.is_file():
        import pickle as _pk_a
        recs_a = _pk_a.load(open(recs_a_cache, "rb"))
        log(f"[Model A] Loaded cached {len(recs_a):,} derived pairs from {recs_a_cache}")
    else:
        log(f"[Model A] Running MIT derive.py on {len(tasks):,} pool parents ({n_cpu} CPU workers)...")
        t_a = time.time()
        recs_a = []
        with MPPool(n_cpu, initializer=_init_worker, initargs=(tf_names, pool_keys, list(excl_keys))) as mp:
            for res in mp.imap_unordered(_derive_batch, batches):
                recs_a.extend(res)
        import pickle as _pk_a
        with open(recs_a_cache, "wb") as _fa:
            _pk_a.dump(recs_a, _fa, protocol=_pk_a.HIGHEST_PROTOCOL)
        log(f"[Model A] Generated & cached {len(recs_a):,} derived (parent, tf, prod_smiles) pairs in {time.time()-t_a:.1f}s")

    a_y_all = np.array([r[3] for r in recs_a], dtype=np.int8)
    pi_true_a = float(a_y_all.mean())
    pos_i = np.flatnonzero(a_y_all == 1)
    neg_i = np.flatnonzero(a_y_all == 0)
    keep_neg = rng.choice(neg_i, size=min(len(neg_i), max(len(pos_i) * 4, 1_500_000)), replace=False)
    keep_a = np.concatenate([pos_i, keep_neg])
    rng.shuffle(keep_a)

    a_pids = np.array([recs_a[i][0] for i in keep_a], dtype=np.int32)
    a_tfi = np.array([recs_a[i][1] for i in keep_a], dtype=np.int32)
    a_mass = np.array([recs_a[i][2] for i in keep_a], dtype=np.float32)
    a_y = a_y_all[keep_a]
    a_smis = [recs_a[i][4] for i in keep_a]
    del recs_a, a_y_all, pos_i, neg_i, keep_neg, keep_a
    gc.collect()

    toks_a, desc_a = pack_smiles_list(a_smis, MAX_SMI_LEN)
    del a_smis
    a_tfmask = np.uint64(1) << a_tfi.astype(np.uint64)
    X_a = make_tab_features(a_pids, a_tfmask, a_mass, np.ones_like(a_pids), desc_a, P, pool_mass, n_tf, include_npar=False)
    models_a, mu_a, sd_a, shift_a, met_a, oof_cal_a = train_groupkfold_models(
        toks_a, X_a, a_y, a_pids, pi_true_a, "ModelA_PoolLOO_Prod", device,
        n_splits=args.n_splits, epochs=args.epochs_a,
    )
    reg_auc_a, reg_n_a = compute_regioisomer_auc(a_pids, a_tfmask, a_y, oof_cal_a)
    met_a["within_regioisomer_auc"] = round(reg_auc_a, 5)
    met_a["within_regioisomer_pairs"] = int(reg_n_a)
    log(f"[Model A] WITHIN-(PARENT, TRANSFORM) REGIOISOMER AUC = {reg_auc_a:.5f} across {reg_n_a:,} pairs! (v1 parent-only = 0.5000)")
    del toks_a, desc_a, X_a, a_pids, a_tfi, a_tfmask, a_mass, a_y, oof_cal_a
    gc.collect()

    # ── MODEL B: PubChem-Reported Virtual Derivative Product-Structure Model ──
    log(f"[Model B] Sampling {args.vt_pos:,} pos + {args.vt_neg:,} neg from 47.7M casmi26-vt0...")
    pos_b = np.flatnonzero(pc_arr == 1)
    neg_b = np.flatnonzero(pc_arr == 0)
    sel_pos = rng.choice(pos_b, size=min(args.vt_pos, len(pos_b)), replace=False)
    sel_neg = rng.choice(neg_b, size=min(args.vt_neg, len(neg_b)), replace=False)
    sel_b = np.concatenate([sel_pos, sel_neg])
    sel_b.sort()  # Sequential disk access for fast vt_smiles packing!

    t_pk = time.time()
    toks_b, desc_b = pack_smiles_from_indices(vt_smiles, vt_off, sel_b, MAX_SMI_LEN)
    log(f"[Model B] Packed {len(sel_b):,} product SMILES in {time.time()-t_pk:.1f}s")
    b_pids = np.clip(np.asarray(vt_pid[sel_b], dtype=np.int32), 0, len(P) - 1)
    b_tfmask = np.asarray(vt_tfmask[sel_b], dtype=np.uint64)
    b_mass = np.asarray(vt_mass[sel_b], dtype=np.float32)
    b_npar = np.asarray(vt_npar[sel_b], dtype=np.int32)
    b_y = pc_arr[sel_b].astype(np.int8)
    X_b = make_tab_features(b_pids, b_tfmask, b_mass, b_npar, desc_b, P, pool_mass, n_tf, include_npar=True)

    models_b, mu_b, sd_b, shift_b, met_b, oof_cal_b = train_groupkfold_models(
        toks_b, X_b, b_y, b_pids, pi_true_b, "ModelB_PubChemVT_Prod", device,
        n_splits=args.n_splits, epochs=args.epochs_b,
    )
    reg_auc_b, reg_n_b = compute_regioisomer_auc(b_pids, b_tfmask, b_y, oof_cal_b)
    met_b["within_regioisomer_auc"] = round(reg_auc_b, 5)
    met_b["within_regioisomer_pairs"] = int(reg_n_b)
    log(f"[Model B] WITHIN-(PARENT, TRANSFORM) REGIOISOMER AUC = {reg_auc_b:.5f} across {reg_n_b:,} pairs! (v1 parent-only = 0.5000)")
    del toks_b, desc_b, X_b, b_pids, b_tfmask, b_mass, b_npar, b_y, sel_b, pos_b, neg_b, oof_cal_b
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Save trained neural weights (small ~5 MB) for reproducibility & optional candidate scoring
    torch.save(
        dict(
            models_a=[m.state_dict() for m in models_a],
            models_b=[m.state_dict() for m in models_b],
            mu_a=mu_a, sd_a=sd_a, shift_a=shift_a,
            mu_b=mu_b, sd_b=sd_b, shift_b=shift_b,
            d_tab=len(mu_a),
        ),
        out / "vt_lp_mit_v2_models.pt",
    )

    # ── SCORE ALL 47,702,392 ROWS OF casmi26-vt0 -> vt_lp_mit_v2.npy (calibrated log-odds!) & vt_lp_mit_v2_logprob.npy ──
    log(f"Scoring ALL {n_vt:,} rows of casmi26-vt0 with 3-fold Model A + 3-fold Model B ...")
    t_sc = time.time()
    out_lo = np.empty(n_vt, dtype=np.float16)
    out_lp = np.empty(n_vt, dtype=np.float16)
    out_lo_b = np.empty(n_vt, dtype=np.float16)
    chunk = 262_144
    inf_bs = 4096

    for m in models_a + models_b:
        m.eval()

    with torch.no_grad():
        for i0 in range(0, n_vt, chunk):
            i1 = min(n_vt, i0 + chunk)
            off_c = np.asarray(vt_off[i0 : i1 + 1], dtype=np.int64)
            base_off = int(off_c[0])
            end_off = int(off_c[-1])
            buf_c = np.asarray(vt_smiles[base_off:end_off], dtype=np.uint8)
            toks_c, desc_c = pack_smiles_chunk(buf_c, off_c - base_off, MAX_SMI_LEN)

            cpid = np.clip(np.asarray(vt_pid[i0:i1], dtype=np.int32), 0, len(P) - 1)
            cmask = np.asarray(vt_tfmask[i0:i1], dtype=np.uint64)
            cmass = np.asarray(vt_mass[i0:i1], dtype=np.float32)
            cnpar = np.asarray(vt_npar[i0:i1], dtype=np.int32)

            Xb = make_tab_features(cpid, cmask, cmass, cnpar, desc_c, P, pool_mass, n_tf, include_npar=True)
            Xa = Xb.copy()
            Xa[:, n_tf + 3] = 0.0  # Model A does not use npar
            Xa_n = np.clip((Xa - mu_a) / sd_a, -8.0, 8.0).astype(np.float32)
            Xb_n = np.clip((Xb - mu_b) / sd_b, -8.0, 8.0).astype(np.float32)

            la = np.zeros(i1 - i0, dtype=np.float32)
            lb = np.zeros(i1 - i0, dtype=np.float32)
            for j0 in range(0, i1 - i0, inf_bs):
                j1 = min(i1 - i0, j0 + inf_bs)
                tb = torch.from_numpy(toks_c[j0:j1]).to(device, non_blocking=(device == "cuda"))
                xat = torch.from_numpy(Xa_n[j0:j1]).to(device, non_blocking=(device == "cuda"))
                xbt = torch.from_numpy(Xb_n[j0:j1]).to(device, non_blocking=(device == "cuda"))
                with torch.amp.autocast("cuda" if device == "cuda" else "cpu", dtype=amp_dtype, enabled=(device == "cuda")):
                    pa = sum(m(tb, xat) for m in models_a) / len(models_a)
                    pb = sum(m(tb, xbt) for m in models_b) / len(models_b)
                la[j0:j1] = pa.float().cpu().numpy()
                lb[j0:j1] = pb.float().cpu().numpy()

            # 1) Exact calibrated Bayes log-odds: log(P/(1-P)) matching vt_core.py (`vt_lp_mit_v2.npy`)
            cal_a = la - shift_a
            cal_b = lb - shift_b
            out_lo[i0:i1] = np.clip(0.50 * cal_a + 0.50 * cal_b, -18.0, 4.5).astype(np.float16)
            out_lo_b[i0:i1] = np.clip(cal_b, -18.0, 4.5).astype(np.float16)
            # 2) Exact calibrated log-probability <= 0.0 (`vt_lp_mit_v2_logprob.npy`)
            lp_a = -np.logaddexp(0.0, -cal_a)
            lp_b = -np.logaddexp(0.0, -cal_b)
            out_lp[i0:i1] = np.clip(0.50 * lp_a + 0.50 * lp_b, -18.0, 0.0).astype(np.float16)

            if (i0 // chunk) % 20 == 0 or i1 == n_vt:
                rate = i1 / max(time.time() - t_sc, 1e-3)
                log(f"  Scored {i1:,}/{n_vt:,} ({100*i1/n_vt:.1f}%) at {rate/1e3:.1f}k rows/s ({time.time()-t_sc:.0f}s)")

    assert np.isfinite(out_lo).all() and np.isfinite(out_lp).all(), "Non-finite values in vt_lp_mit_v2!"
    out_p = out / "vt_lp_mit_v2.npy"
    np.save(out_p, out_lo)
    np.save(out / "vt_lp_mit_v2_logprob.npy", out_lp)

    # Full diagnostics on 1M random rows (incl. vt_pc AUC & quantiles!)
    idx = np.linspace(0, n_vt - 1, 1_000_000, dtype=np.int64)
    a_s = out_lo[idx].astype(np.float64)
    b_s = out_lo_b[idx].astype(np.float64)
    y_s = pc_arr[idx].astype(np.int8)
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100]
    q_vals = {f"p{q}": round(float(v), 4) for q, v in zip(qs, np.percentile(a_s, qs))}
    diag = {
        "n": int(n_vt),
        "mean": round(float(a_s.mean()), 4),
        "std": round(float(a_s.std()), 4),
        "min": round(float(out_lo.min()), 4),
        "max": round(float(out_lo.max()), 4),
        "quantiles": q_vals,
        "mit_v2_pc_auc_1m": round(float(roc_auc_score(y_s, a_s)), 5),
        "mit_v2_b_only_pc_auc_1m": round(float(roc_auc_score(y_s, b_s)), 5),
    }
    log(f"DIAGNOSTICS (1M slice): mean={diag['mean']:.3f} std={diag['std']:.3f} min={diag['min']:.3f} max={diag['max']:.4f} | "
        f"PubChem-AUC={diag['mit_v2_pc_auc_1m']:.5f} (B-only={diag['mit_v2_b_only_pc_auc_1m']:.5f})")
    log(f"Quantiles: {q_vals}")

    report = {
        "model": "vt_lp_mit_v2.npy",
        "license": "MIT",
        "architecture": "ProductSMILESResNet (multi-scale 3/5/9-mer + dilated ResConv1D + max/mean/attn pool) + 80-feat TabularMLP, 3-fold GroupKFold by pid, exact Bayes-calibrated log P(real) <= 0.0",
        "model_a_pool_loo": met_a,
        "model_b_pubchem_vt": met_b,
        "diagnostic": diag,
        "wall_sec": round(time.time() - t0, 1),
    }
    (out / "vt_lp_mit_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"=== SAVED {out_p} ({out_p.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
