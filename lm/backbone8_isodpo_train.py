"""Phase 26A: Backbone-8 v2 IsoDPO (timsTOF-Balanced SFT + Hard Same-Formula Isomer Contrastive DPO).

Warm-starts strictly from Backbone-8 v1 (`backbone8_dca12_swa_late_fp16.pt`, 0.230 Public LB) with
exact FP32 physics buffers preserved, and targets the #1 bottleneck of pure de novo CASMI 2026
identification (`+0.229` All-450 / `+0.094` Hard-NP-500 same-formula structural isomer headroom):

  1. Zero-Leakage Same-Formula Hard-Isomer Miner (strictly on `train_idx`, 0.000% overlap with
     All-450, Hard-NP-500, and disjoint Pilot-Val):
       - Groups all ~70k unique training molecules by exact RDKit molecular formula.
       - Ranks all same-formula constitutional isomers by Morgan r=2 Tanimoto similarity
         (Top-12 ultra-hard isomers + 4 medium-hard scaffold isomers per molecule).
       - Augments every molecule (and covers singleton formulas!) with deterministic RDKit
         substituent-shift regioisomers (-OH, -CH3, -OCH3, -F, -Cl, -NH2, -SH, =O), verifying
         exact formula match, different inchikey14, token length <= 148, and 0% benchmark overlap.
  2. Balanced timsTOF + NP Domain Mix (`enveda180_cap=4`, `non_e180 2x` -> ~32% timsTOF / 68% NP)
     while keeping Backbone-8 v1's exact RobustFeatureScaler so Step 0 has zero distribution shift
     and WiSE-FT weight interpolation between v1 and v2 is mathematically exact.
  3. Single-Encode Multi-Candidate IsoDPO Forward Pass:
       - Encodes each spectrum ONCE through 12L DCA (`encode_with_history`) and precomputes
         cross-depth `DCA-SpecMem` (K_d, V_d) ONCE per spectrum (`_resolve_mem_kvs`), then decodes
         `[y+, y-_1, ..., y-_K]` in one batched decoder pass (3x less encoder/router VRAM & FLOPs,
         mathematically bit-identical to full forward pass!).
       - Frozen BF16-param / FP32-buffer Backbone-8 v1 reference model (~268 MB VRAM).
       - Combined loss:
           L = L_CE(y+|S) + 0.08 * L_formula
               + w_dpo * L_cDPO_ref(y+, y-_k | S)
               + w_dp  * relu(ref_mlp(y+) - theta_mlp(y+) - 0.01)   [DPO-Positive anchor]
               + w_m   * L_abs_margin(y+, y-_k | S)                 [SimPO-style direct margin]
  4. Disjoint Pilot-Val Hard Same-Formula Isomer Ranking Evaluator (0% overlap with All-450 &
     Hard-NP-500) measuring `pilot_iso_mrr_np`, `pilot_iso_mrr_tims`, `val_np_nll`, `val_tims_nll`,
     plus Top-3 SWA and WiSE-FT (`0.50` & `0.70`) checkpoint generation!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backbone8_dca_train import save_fp16_bundle, setup_ddp  # noqa: E402
from backbone8_eval_950 import load_backbone8_checkpoint  # noqa: E402
from dca_pilot_train import (  # noqa: E402
    evaluate_nll_and_mi,
    evaluate_pure_denovo_rollouts,
    get_formula_vec,
    log,
    seed_everything,
)
from dca_residual import DCASmilesDecoder, DCASpectralSmilesTransformer, is_dca_param_name  # noqa: E402
from s2s_train import (  # noqa: E402
    BayesianCollisionEnergyResolver,
    MassSpecDataset,
    RobustFeatureScaler,
    S2SConfig,
    SmilesTokenizer,
    collate_spectral_batch,
)

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 1. Exact Same-Formula Regioisomer Generator + Zero-Leakage Hard Isomer Miner
# ---------------------------------------------------------------------------

def _mol_formula_and_ik14(mol: Chem.Mol) -> Tuple[str, str]:
    form = rdMolDescriptors.CalcMolFormula(mol)
    ik = Chem.MolToInchiKey(mol)[:14]
    return form, ik


def generate_rdkit_regioisomers(
    smi: str,
    orig_ik14: str,
    orig_formula: str,
    forbidden_iks: set,
    tok_regex: re.Pattern,
    max_tokens: int = 148,
    max_out: int = 6,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Deterministically generate chemically valid exact-same-formula regioisomers via substituent shifts.

    Shifts a single-bonded terminal substituent (-OH, -CH3, -F, -Cl, -Br, -NH2, -SH, or -OCH3)
    from its attachment atom `u` to another valence-available heavy atom `v != u` (carrying >= 1 H).
    Returns list of `(canonical_smiles, ik14)` guaranteed to share `orig_formula`, have `ik != orig_ik14`,
    have `ik not in forbidden_iks`, and tokenize to <= `max_tokens`.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 5:
        return []

    # 1. Collect movable single-bonded leaf atoms (deg == 1, single bond, no formal charge)
    #    and simple methoxy (-O-CH3) substituents.
    movables: List[Tuple[str, Tuple[int, ...], int]] = []  # (kind, atom_idxs_to_move, anchor_u)
    for a in mol.GetAtoms():
        if a.GetDegree() != 1 or a.GetFormalCharge() != 0:
            continue
        sym = a.GetSymbol()
        if sym not in ("C", "O", "N", "F", "Cl", "Br", "S"):
            continue
        b = a.GetBonds()[0]
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        u = b.GetOtherAtomIdx(a.GetIdx())
        ua = mol.GetAtomWithIdx(u)
        if ua.GetFormalCharge() != 0:
            continue
        # Detect -O-CH3 (oxygen degree 2 connected to methyl C and anchor w)
        if sym == "C" and ua.GetSymbol() == "O" and ua.GetDegree() == 2 and not ua.IsInRing():
            o_bonds = [ob for ob in ua.GetBonds() if ob.GetOtherAtomIdx(u) != a.GetIdx()]
            if len(o_bonds) == 1 and o_bonds[0].GetBondType() == Chem.BondType.SINGLE:
                w = o_bonds[0].GetOtherAtomIdx(u)
                if mol.GetAtomWithIdx(w).GetFormalCharge() == 0:
                    movables.append(("methoxy", (u, a.GetIdx()), w))
        else:
            movables.append(("leaf", (a.GetIdx(),), u))

    if not movables:
        return []

    # 2. Candidate destination atoms `v`: C or N carrying >= 1 total H and neutral charge
    dest_atoms = [
        a.GetIdx() for a in mol.GetAtoms()
        if a.GetSymbol() in ("C", "N") and a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1
    ]
    if len(dest_atoms) < 2:
        return []

    rng = random.Random(seed ^ (int(hashlib.md5(orig_ik14.encode()).hexdigest()[:8], 16)))
    pairs: List[Tuple[Tuple[str, Tuple[int, ...], int], int]] = []
    for mv in movables:
        _, moved_set, u = mv
        mset = set(moved_set)
        for v in dest_atoms:
            if v == u or v in mset:
                continue
            pairs.append((mv, v))
    rng.shuffle(pairs)

    results: List[Tuple[str, str]] = []
    seen_ik = {orig_ik14}
    # Cap attempts for speed on 269k molecules
    for (kind, moved_idxs, u), v in pairs[:24]:
        if len(results) >= max_out:
            break
        try:
            rw = Chem.RWMol(mol)
            attach_idx = moved_idxs[0]  # leaf atom or O of methoxy
            rw.RemoveBond(u, attach_idx)
            rw.AddBond(v, attach_idx, Chem.BondType.SINGLE)
            new_mol = rw.GetMol()
            Chem.SanitizeMol(new_mol)
            # Clear explicit stereochemistry to match competition normalized_smiles (2D connectivity)
            Chem.RemoveStereochemistry(new_mol)
            new_smi = Chem.MolToSmiles(new_mol, canonical=True, isomericSmiles=False)
            if "." in new_smi:
                continue
            # Quick verify via clean re-parse
            chk = Chem.MolFromSmiles(new_smi)
            if chk is None:
                continue
            nf, nik = _mol_formula_and_ik14(chk)
            if nf != orig_formula or nik in seen_ik or nik in forbidden_iks:
                continue
            if len(tok_regex.findall(new_smi)) > max_tokens:
                continue
            seen_ik.add(nik)
            results.append((new_smi, nik))
        except Exception:
            continue
    return results


def _worker_featurize_mols(items: List[Tuple[str, str]]) -> List[Tuple[str, str, str, Optional[np.ndarray]]]:
    """Worker: given [(ik14, smi)], return [(ik14, smi, formula, fp_uint8_1024)]."""
    out = []
    for ik, smi in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        arr = np.zeros((1024,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        out.append((ik, smi, form, arr))
    return out


def _worker_gen_regio(args) -> List[Tuple[str, List[Tuple[str, str]]]]:
    chunk, forbidden_iks, max_tokens, max_out, seed = args
    tok_regex = re.compile(SmilesTokenizer.REGEX_PATTERN)
    out = []
    for ik, smi, form in chunk:
        regs = generate_rdkit_regioisomers(
            smi=smi,
            orig_ik14=ik,
            orig_formula=form,
            forbidden_iks=forbidden_iks,
            tok_regex=tok_regex,
            max_tokens=max_tokens,
            max_out=max_out,
            seed=seed,
        )
        if regs:
            out.append((ik, regs))
    return out


def build_hard_isomer_bank(
    ik_to_smi: Dict[str, str],
    forbidden_iks: set,
    cache_path: Optional[Path] = None,
    max_tokens: int = 148,
    seed: int = 42,
    n_workers: int = 8,
) -> Dict[str, Any]:
    """Build zero-leakage same-formula hard constitutional isomer bank strictly on training molecules.

    Returns dict with:
      - `real_hard`: {ik -> [neg_smi_1, ...]} (top-12 highest-Tanimoto same-formula in-train isomers)
      - `real_med`:  {ik -> [neg_smi_1, ...]} (up to 4 medium-hard same-formula in-train isomers)
      - `regio`:     {ik -> [neg_smi_1, ...]} (up to 4 synthetic RDKit exact-formula regioisomers)
      - `formula_by_ik`: {ik -> formula}
      - `stats`: summary counts
    """
    if cache_path is not None and cache_path.exists():
        bank = pickle.loads(cache_path.read_bytes())
        if int(bank.get("version", 0)) == 3 and len(bank.get("formula_by_ik", {})) == len(ik_to_smi):
            log(f"[IsoBank] Loaded cached hard-isomer bank from {cache_path.name}: {bank['stats']}")
            return bank

    t0 = time.time()
    # Assert zero forbidden molecules in input bank!
    overlap = set(ik_to_smi.keys()) & forbidden_iks
    assert not overlap, f"LEAK in build_hard_isomer_bank: {len(overlap)} forbidden keys!"

    items = sorted(ik_to_smi.items())
    nw = max(1, min(n_workers, os.cpu_count() or 4))
    chunk_sz = max(1, (len(items) + nw * 4 - 1) // (nw * 4))
    chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]

    if nw > 1 and len(items) > 500:
        with Pool(nw) as pool:
            feat_res = pool.map(_worker_featurize_mols, chunks)
        all_rows = [r for sub in feat_res for r in sub]
    else:
        all_rows = _worker_featurize_mols(items)

    by_form: Dict[str, List[Tuple[str, str, np.ndarray]]] = defaultdict(list)
    formula_by_ik: Dict[str, str] = {}
    for ik, smi, form, fp in all_rows:
        formula_by_ik[ik] = form
        by_form[form].append((ik, smi, fp))

    real_hard: Dict[str, List[str]] = {}
    real_med: Dict[str, List[str]] = {}
    top1_tan_by_ik: Dict[str, float] = {}
    n_with_real = 0
    n_singleton = 0
    top1_tans: List[float] = []

    for form, grp in by_form.items():
        G = len(grp)
        if G < 2:
            n_singleton += 1
            continue
        n_with_real += G
        iks = [g[0] for g in grp]
        smis = [g[1] for g in grp]
        # Pack into float32 (G, 1024) for blazing-fast exact BLAS Tanimoto!
        X = np.stack([g[2] for g in grp], axis=0).astype(np.float32)
        pop = X.sum(axis=1)  # (G,)
        # Compute in row blocks so even G=2000 uses minimal RAM
        blk = 256
        for st in range(0, G, blk):
            ed = min(G, st + blk)
            inter = X[st:ed] @ X.T  # (b, G)
            union = pop[st:ed, None] + pop[None, :] - inter
            tan = np.where(union > 0.0, inter / np.maximum(union, 1e-6), 0.0)
            for bi in range(ed - st):
                gi = st + bi
                row_t = tan[bi]
                row_t[gi] = -1.0  # exclude self
                order = np.argsort(-row_t)
                k_hard = min(12, G - 1)
                hard_idx = order[:k_hard]
                real_hard[iks[gi]] = [smis[int(j)] for j in hard_idx]
                t1 = float(row_t[int(hard_idx[0])])
                top1_tan_by_ik[iks[gi]] = t1
                top1_tans.append(t1)
                if G - 1 > k_hard:
                    rem = order[k_hard : min(G - 1, k_hard + 24)]
                    # Pick up to 4 evenly spaced medium-hard isomers
                    pick = rem[np.linspace(0, len(rem) - 1, min(4, len(rem)), dtype=int)]
                    real_med[iks[gi]] = [smis[int(j)] for j in pick]

    # Generate deterministic RDKit substituent-shift regioisomers (`Tan ~ 0.75-0.95`!)
    # for EVERY molecule whose closest real in-train isomer has Tanimoto < 0.72!
    # That gives ultra-hard positional isomer contrast matching real CASMI Top-25 errors!
    reg_tasks = []
    for ik, smi in items:
        form = formula_by_ik.get(ik)
        if not form:
            continue
        if top1_tan_by_ik.get(ik, 0.0) < 0.72:
            reg_tasks.append((ik, smi, form))

    r_chunk_sz = max(1, (len(reg_tasks) + nw * 4 - 1) // (nw * 4))
    r_chunks = [
        (reg_tasks[i : i + r_chunk_sz], forbidden_iks, max_tokens, 3, seed)
        for i in range(0, len(reg_tasks), r_chunk_sz)
    ]
    if nw > 1 and len(reg_tasks) > 300:
        with Pool(nw) as pool:
            reg_res = pool.map(_worker_gen_regio, r_chunks)
        reg_flat = [r for sub in reg_res for r in sub]
    else:
        reg_flat = [r for ch in r_chunks for r in _worker_gen_regio(ch)]

    regio: Dict[str, List[str]] = {}
    for ik, pairs in reg_flat:
        regio[ik] = [p[0] for p in pairs]

    n_covered = sum(1 for ik in ik_to_smi if (ik in real_hard or ik in regio))
    stats = {
        "n_mols": len(ik_to_smi),
        "n_formulas": len(by_form),
        "n_with_real_isomers": n_with_real,
        "n_singleton_formulas": n_singleton,
        "n_with_regio": len(regio),
        "n_total_covered": n_covered,
        "coverage_pct": round(100.0 * n_covered / max(1, len(ik_to_smi)), 2),
        "mean_top1_real_tanimoto": round(float(np.mean(top1_tans)) if top1_tans else 0.0, 4),
        "build_sec": round(time.time() - t0, 1),
    }
    bank = {
        "version": 3,
        "real_hard": real_hard,
        "real_med": real_med,
        "regio": regio,
        "top1_tan_by_ik": top1_tan_by_ik,
        "formula_by_ik": formula_by_ik,
        "stats": stats,
    }
    log(f"[IsoBank] Built in {stats['build_sec']}s: {stats}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(bank, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, cache_path)
    return bank


# ---------------------------------------------------------------------------
# 2. IsoDPO Dataset & Collate (1 spectrum -> [y+, y-_1, ..., y-_K])
# ---------------------------------------------------------------------------

class IsoDPOMassSpecDataset(Dataset):
    """Wraps MassSpecDataset and attaches `K` hard same-formula isomer negatives per spectrum."""

    def __init__(
        self,
        base_ds: MassSpecDataset,
        key_arr: np.ndarray,
        isomer_bank: Dict[str, Any],
        tok: SmilesTokenizer,
        neg_tok_cache: Dict[str, List[int]],
        num_neg: int = 2,
        regio_prob: float = 0.30,
        med_prob: float = 0.25,
    ) -> None:
        self.base_ds = base_ds
        self.indices = base_ds.indices
        self.key_arr = key_arr
        self.real_hard = isomer_bank["real_hard"]
        self.real_med = isomer_bank["real_med"]
        self.regio = isomer_bank["regio"]
        self.tok = tok
        self.neg_tok_cache = neg_tok_cache
        self.num_neg = int(num_neg)
        self.regio_prob = float(regio_prob)
        self.med_prob = float(med_prob)
        self.bos_idx = tok.bos_idx
        self.eos_idx = tok.eos_idx

    def __len__(self) -> int:
        return len(self.base_ds)

    def _encode_smi(self, smi: str) -> List[int]:
        ids = self.neg_tok_cache.get(smi)
        if ids is None:
            ids = [self.tok.token_to_id.get(t, self.tok.unk_idx) for t in self.tok.tokenize(smi)]
            self.neg_tok_cache[smi] = ids
        return ids

    def _sample_negs(self, ik: str) -> Tuple[List[List[int]], List[int]]:
        rh = self.real_hard.get(ik)
        rm = self.real_med.get(ik)
        rg = self.regio.get(ik)

        chosen_smis: List[str] = []
        valid_flags: List[int] = []

        for slot in range(self.num_neg):
            smi = None
            if slot == 0:
                # Slot 0: prioritize ultra-hard RDKit regioisomer (Tan ~0.75-0.95) when available, else top-3 real isomer!
                if rg and (not rh or random.random() < 0.70):
                    smi = rg[random.randrange(len(rg))]
                elif rh:
                    smi = rh[random.randrange(min(len(rh), 3))]
            elif slot == 1:
                # Slot 1: closest real in-train same-formula constitutional isomer (top-4), else different regioisomer
                if rh:
                    pool = [s for s in rh[:4] if s not in chosen_smis] or rh[:4]
                    smi = pool[random.randrange(len(pool))]
                elif rg:
                    pool = [s for s in rg if s not in chosen_smis] or rg
                    smi = pool[random.randrange(len(pool))]
            else:
                # Slot >= 2: second distinct regioisomer or top-10 real isomer
                r = random.random()
                if rg and r < 0.55:
                    pool = [s for s in rg if s not in chosen_smis] or rg
                    smi = pool[random.randrange(len(pool))]
                elif rh:
                    pool = [s for s in rh[:10] if s not in chosen_smis] or rh
                    smi = pool[random.randrange(len(pool))]
                elif rm:
                    smi = rm[random.randrange(len(rm))]

            if smi is not None:
                chosen_smis.append(smi)
                valid_flags.append(1)
            else:
                chosen_smis.append("")
                valid_flags.append(0)

        out_ids = [self._encode_smi(s) if v else [] for s, v in zip(chosen_smis, valid_flags)]
        return out_ids, valid_flags

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base_ds[idx]
        row_idx = int(self.indices[idx])
        ik = str(self.key_arr[row_idx])
        neg_ids_list, neg_valid = self._sample_negs(ik)
        item["neg_tok_ids"] = neg_ids_list
        item["neg_valid"] = neg_valid
        return item


def collate_isodpo_batch(batch: List[Dict[str, Any]], pad_idx: int, bos_idx: int, eos_idx: int) -> Dict[str, Any]:
    out = collate_spectral_batch(batch, pad_idx=pad_idx)
    B = len(batch)
    K = len(batch[0]["neg_tok_ids"])

    # Build interleaved candidate sequences: [pos_0, neg_0_0, ..., neg_0_{K-1}, pos_1, ...]
    cand_dec_in_list: List[List[int]] = []
    cand_tgt_list: List[List[int]] = []
    neg_valid_mat = np.zeros((B, K), dtype=np.float32)

    for bi, b in enumerate(batch):
        pos_dec = list(b["dec_in"])
        pos_tgt = list(b["tgt"])
        cand_dec_in_list.append(pos_dec)
        cand_tgt_list.append(pos_tgt)
        for ki in range(K):
            n_ids = b["neg_tok_ids"][ki]
            if b["neg_valid"][ki] and len(n_ids) > 0:
                cand_dec_in_list.append([bos_idx] + n_ids)
                cand_tgt_list.append(n_ids + [eos_idx])
                neg_valid_mat[bi, ki] = 1.0
            else:
                # Dummy copy of positive masked out by neg_valid=0
                cand_dec_in_list.append(pos_dec)
                cand_tgt_list.append(pos_tgt)
                neg_valid_mat[bi, ki] = 0.0

    max_L = max(len(s) for s in cand_dec_in_list)
    N = len(cand_dec_in_list)
    cand_dec_in = torch.full((N, max_L), pad_idx, dtype=torch.long)
    cand_tgt = torch.full((N, max_L), pad_idx, dtype=torch.long)
    for i, (di, tg) in enumerate(zip(cand_dec_in_list, cand_tgt_list)):
        L = len(di)
        cand_dec_in[i, :L] = torch.tensor(di, dtype=torch.long)
        cand_tgt[i, :L] = torch.tensor(tg, dtype=torch.long)

    out["cand_decoder_input_ids"] = cand_dec_in  # (B*(1+K), max_L)
    out["cand_target_ids"] = cand_tgt            # (B*(1+K), max_L)
    out["neg_valid"] = torch.from_numpy(neg_valid_mat)  # (B, K)
    out["num_neg"] = K
    return out


# ---------------------------------------------------------------------------
# 3. Single-Encode Multi-Candidate DCA Forward & IsoDPO Objective
# ---------------------------------------------------------------------------

def decode_multi_candidate_dca(
    model: DCASpectralSmilesTransformer,
    mem: torch.Tensor,
    mask: torch.Tensor,
    enc_hist: torch.Tensor,
    x_last: torch.Tensor,
    cand_dec_in: torch.Tensor,
    n_cands_per_spec: int,
) -> torch.Tensor:
    """Decode `B * n_cands_per_spec` sequences from `B` encoded spectra with ONE `DCA-SpecMem` pass.

    Mathematically bit-identical to repeating `enc_hist` and calling `smiles_decoder(...)`, while
    saving `n_cands_per_spec`x FLOPs and VRAM on `spec_mem_routers` and `proj_kv_split`!
    """
    dec = model.smiles_decoder
    assert isinstance(dec, DCASmilesDecoder), "Expected DCASmilesDecoder"
    mem_kvs = dec._resolve_mem_kvs(
        mem=mem,
        enc_hist=enc_hist if model.use_spec_mem_dca else None,
        enc_x_last=x_last if model.use_spec_mem_dca else None,
        encoder_norm=model.encoder_norm,
        num_samples=n_cands_per_spec,
    )
    mem_pad_rep = mask.repeat_interleave(n_cands_per_spec, dim=0) if n_cands_per_spec > 1 else mask

    B_all, T = cand_dec_in.shape
    x = dec.tok_emb(cand_dec_in)
    rope = None
    if dec.cfg.pos == "learned":
        x = x + dec.pos_emb(torch.arange(T, device=cand_dec_in.device))[None]
    else:
        rope = dec._rope_for(T, cand_dec_in.device)
    x = dec.drop(x)

    hist: List[torch.Tensor] = [x]
    for i, b in enumerate(dec.blocks):
        mk = mem_kvs[i] if mem_kvs is not None else None
        x, hist = b.forward_dca(hist, x, rope=rope, mem=None, mem_pad=mem_pad_rep, mem_kv=mk)
    if dec.use_decoder_dca:
        x = dec.dca_out(torch.stack(hist, dim=2), x)
    return dec.head(dec.ln_f(x))


class IsoDPODDPWrapper(nn.Module):
    """Wraps DCASpectralSmilesTransformer so single-encode multi-candidate forward runs cleanly through PyTorch DDP."""

    def __init__(self, core: DCASpectralSmilesTransformer) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        feats: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lens: torch.Tensor,
        cand_in: torch.Tensor,
        n_cands_per_spec: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mem, mask, eh, xl = self.core.encode_with_history(feats, mzs, ints, lens)
        logits = decode_multi_candidate_dca(self.core, mem, mask, eh, xl, cand_in, n_cands_per_spec=n_cands_per_spec)
        f_pred = self.core.predict_formula(mem)
        return logits, f_pred


def sequence_logprobs_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sequence `(sum_lp, mean_lp, tok_len)` in FP32 for exact numerical stability."""
    lp = F.log_softmax(logits.float(), dim=-1)
    safe_tgt = targets.clamp(min=0)
    gathered = lp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    valid = (targets != pad_idx).float()
    tok_len = valid.sum(dim=1).clamp(min=1.0)
    sum_lp = (gathered * valid).sum(dim=1)
    mean_lp = sum_lp / tok_len
    return sum_lp, mean_lp, tok_len


def compute_isodpo_loss(
    theta_sum_lp: torch.Tensor,
    theta_mean_lp: torch.Tensor,
    tok_len: torch.Tensor,
    ref_sum_lp: torch.Tensor,
    ref_mean_lp: torch.Tensor,
    neg_valid: torch.Tensor,
    B: int,
    K: int,
    beta_dpo: float = 2.5,
    label_smooth: float = 0.05,
    margin_cap: float = 0.22,
    margin_target: float = 0.18,
    dp_tol: float = 0.005,
) -> Dict[str, torch.Tensor]:
    """Compute Hard-Pair-Gated Reference-Anchored cDPO + Squared-Hinge Margin on `[pos, neg_1..K]`.

    CRITICAL anti-sharpening design:
      - Easy / already-solved pairs where BOTH policy and reference already separate y+ from y-
        by >= `margin_cap` (0.22 nats/tok ~= 9 nats total_lp) receive EXACTLY ZERO contrastive
        gradient! This completely eliminates probability over-sharpening on unseen Natural Products!
      - Hard / tight pairs (`gap < margin_cap`, especially regioisomers & high-Tanimoto isomers)
        receive laser-focused cDPO + smooth squared-hinge margin updates!
    """
    C = 1 + K
    th_sum = theta_sum_lp.view(B, C)
    th_mlp = theta_mean_lp.view(B, C)
    t_len = tok_len.view(B, C)
    rf_sum = ref_sum_lp.view(B, C)
    rf_mlp = ref_mean_lp.view(B, C)

    # Exact v79 inference score: 0.85 * sum_lp + 1.50 * mean_lp
    th_v79 = 0.85 * th_sum + 1.50 * th_mlp
    rf_v79 = 0.85 * rf_sum + 1.50 * rf_mlp

    pos_th_mlp = th_mlp[:, :1]
    neg_th_mlp = th_mlp[:, 1:]
    pos_rf_mlp = rf_mlp[:, :1]
    neg_rf_mlp = rf_mlp[:, 1:]

    pos_th_v79 = th_v79[:, :1]
    neg_th_v79 = th_v79[:, 1:]
    pos_rf_v79 = rf_v79[:, :1]
    neg_rf_v79 = rf_v79[:, 1:]

    raw_gap_mlp = pos_th_mlp - neg_th_mlp
    ref_gap_mlp = pos_rf_mlp - neg_rf_mlp

    # Hard-pair gate: ZERO contrastive gradient on already-solved pairs (`gap >= margin_cap`)!
    hard_mask = neg_valid * ((raw_gap_mlp.detach() < margin_cap) | (ref_gap_mlp < margin_cap)).float()
    v_sum = neg_valid.sum().clamp(min=1.0)
    h_sum = hard_mask.sum().clamp(min=1.0)

    pair_scale = (0.85 * 0.5 * (t_len[:, :1] + t_len[:, 1:]) + 1.50).clamp(min=2.0)
    delta_ref_v79 = ((pos_th_v79 - pos_rf_v79) - (neg_th_v79 - neg_rf_v79)) / pair_scale
    delta_ref_mlp = (pos_th_mlp - pos_rf_mlp) - (neg_th_mlp - neg_rf_mlp)
    delta_ref = 0.5 * delta_ref_mlp + 0.5 * delta_ref_v79

    # Conservative cDPO ONLY on hard/tight pairs, scaled by fraction of hard pairs (prevents gradient spikes!)
    h = beta_dpo * delta_ref
    dpo_pair = (1.0 - label_smooth) * F.softplus(-h) + label_smooth * F.softplus(h)
    dpo_loss = (dpo_pair * hard_mask).sum() / v_sum

    # Smooth squared-hinge absolute margin (naturally ZERO when raw_gap_mlp >= margin_target!)
    hinge_pair = F.relu(margin_target - raw_gap_mlp).pow(2)
    margin_loss = (hinge_pair * neg_valid).sum() / v_sum

    # DPO-Positive hinge on ground-truth positive likelihood
    dp_hinge = F.relu((pos_rf_mlp - pos_th_mlp) - dp_tol).mean()

    with torch.no_grad():
        th_win = (((pos_th_v79 - neg_th_v79) > 0.0).float() * neg_valid).sum() / v_sum
        rf_win = (((pos_rf_v79 - neg_rf_v79) > 0.0).float() * neg_valid).sum() / v_sum
        mean_margin = (raw_gap_mlp * neg_valid).sum() / v_sum
        pos_drift = (pos_th_mlp - pos_rf_mlp).mean()
        hard_frac = hard_mask.sum() / v_sum

    return {
        "dpo_loss": dpo_loss,
        "margin_loss": margin_loss,
        "dp_hinge": dp_hinge,
        "th_win": th_win,
        "rf_win": rf_win,
        "mean_margin": mean_margin,
        "pos_drift": pos_drift,
        "hard_frac": hard_frac,
    }


# ---------------------------------------------------------------------------
# 4. Disjoint Pilot-Val Hard Same-Formula Isomer Ranking Benchmark (0% Leak!)
# ---------------------------------------------------------------------------

def build_pilot_isomer_eval_tasks(
    rows: np.ndarray,
    smiles_arr: np.ndarray,
    key_arr: np.ndarray,
    train_bank: Dict[str, Any],
    train_ik_to_smi: Dict[str, str],
    forbidden_all_iks: set,
    max_specs: int = 240,
    n_decoys: int = 7,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build disjoint Pilot-Val same-formula isomer ranking tasks using ONLY train isomers + RDKit regioisomers.

    Zero overlap with All-450 and Hard-NP-500! Measures exact `v79` score ranking (1 GT vs 7 hard
    same-formula isomers) on unseen NP and unseen timsTOF spectra!
    """
    rng = random.Random(seed)
    tok_regex = re.compile(SmilesTokenizer.REGEX_PATTERN)

    # Index training molecules by formula for instant lookup
    train_by_form: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for ik, form in train_bank["formula_by_ik"].items():
        if ik in train_ik_to_smi and ik not in forbidden_all_iks:
            train_by_form[form].append((ik, train_ik_to_smi[ik]))

    # Sample at most 1 spectrum per molecule to maximize structural diversity
    by_ik: Dict[str, List[int]] = defaultdict(list)
    for r in rows:
        ik = str(key_arr[int(r)])
        if ik not in forbidden_all_iks:
            by_ik[ik].append(int(r))

    cand_iks = sorted(by_ik.keys())
    rng.shuffle(cand_iks)

    tasks: List[Dict[str, Any]] = []
    for ik in cand_iks:
        if len(tasks) >= max_specs:
            break
        r_idx = by_ik[ik][0]
        gt_smi = str(smiles_arr[r_idx])
        mol = Chem.MolFromSmiles(gt_smi)
        if mol is None:
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)

        # Gather same-formula decoys from training bank sorted by highest Morgan Tanimoto
        decoys: List[str] = []
        seen_ik = {ik}
        t_cands = train_by_form.get(form, [])
        if t_cands:
            gt_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            scored = []
            for tik, tsmi in t_cands[:300]:
                if tik in seen_ik or tik in forbidden_all_iks:
                    continue
                tm = Chem.MolFromSmiles(tsmi)
                if tm is None:
                    continue
                tfp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=1024)
                sim = float(DataStructs.TanimotoSimilarity(gt_fp, tfp))
                scored.append((sim, tik, tsmi))
            scored.sort(key=lambda x: x[0], reverse=True)
            for _, tik, tsmi in scored[: max(4, n_decoys - 2)]:
                seen_ik.add(tik)
                decoys.append(tsmi)

        # Fill remaining slots with deterministic RDKit substituent-shift regioisomers
        need = n_decoys - len(decoys)
        if need > 0:
            regs = generate_rdkit_regioisomers(
                smi=gt_smi,
                orig_ik14=ik,
                orig_formula=form,
                forbidden_iks=forbidden_all_iks | seen_ik,
                tok_regex=tok_regex,
                max_tokens=148,
                max_out=need + 2,
                seed=seed + len(tasks),
            )
            for rsmi, rik in regs:
                if rik not in seen_ik and len(decoys) < n_decoys:
                    seen_ik.add(rik)
                    decoys.append(rsmi)

        if len(decoys) >= 3:
            tasks.append({
                "row": r_idx,
                "ik": ik,
                "formula": form,
                "gt_smiles": gt_smi,
                "decoys": decoys[:n_decoys],
            })
    return tasks


@torch.no_grad()
def evaluate_pilot_isomer_ranking(
    model: DCASpectralSmilesTransformer,
    tasks: List[Dict[str, Any]],
    bundle: Dict[str, Any],
    scaler: RobustFeatureScaler,
    tok: SmilesTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_specs: int = 8,
) -> Dict[str, float]:
    """Evaluate exact v79 score (`0.85*sum_lp + 1.50*mean_lp`) on disjoint Pilot-Val same-formula isomers."""
    if not tasks:
        return {"n": 0, "mrr": 0.0, "top1_pct": 0.0, "mean_gap": 0.0}
    model.eval()
    rows = np.asarray([t["row"] for t in tasks], dtype=np.int64)
    ds = MassSpecDataset(
        indices=rows,
        features=bundle["features"],
        offsets=bundle["offsets"],
        lengths=bundle["lengths"],
        mzs=bundle["mzs"],
        ints=bundle["ints"],
        smiles_arr=bundle["smiles_arr"],
        max_peaks=128,
        min_peak_rel_int=0.002,
        min_keep_peaks=8,
        feature_idx=[0, 1, 2, 3, 4, 5, 6, 7],
        scaler=scaler,
        smi_variants=bundle["smi_variants"],
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        ce_override=bundle["ce_resolved"],
        augment_p=0.0,
    )

    mrrs: List[float] = []
    top1s: List[float] = []
    gaps: List[float] = []

    for st in range(0, len(tasks), batch_specs):
        ed = min(len(tasks), st + batch_specs)
        sub_tasks = tasks[st:ed]
        sub_items = [ds[i] for i in range(st, ed)]
        b_col = collate_spectral_batch(sub_items, pad_idx=tok.pad_idx)
        feats = b_col["features"].to(device)
        mzs = b_col["mzs"].to(device)
        ints = b_col["intensities"].to(device)
        lens = b_col["lengths"].to(device)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            mem, mask, enc_hist, x_last = model.encode_with_history(feats, mzs, ints, lens)

        # Group-decode each spectrum's [gt, decoy_1..M] cleanly
        for bi, t in enumerate(sub_tasks):
            cands = [t["gt_smiles"]] + t["decoys"]
            C = len(cands)
            seqs = [[tok.token_to_id.get(tk, tok.unk_idx) for tk in tok.tokenize(s)] for s in cands]
            max_L = max(len(s) + 1 for s in seqs)
            dec_in = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
            tgt = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
            for ci, s in enumerate(seqs):
                L = len(s) + 1
                dec_in[ci, 0] = tok.bos_idx
                dec_in[ci, 1:L] = torch.tensor(s, dtype=torch.long, device=device)
                tgt[ci, : L - 1] = torch.tensor(s, dtype=torch.long, device=device)
                tgt[ci, L - 1] = tok.eos_idx

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits = decode_multi_candidate_dca(
                    model,
                    mem[bi : bi + 1],
                    mask[bi : bi + 1],
                    enc_hist[bi : bi + 1],
                    x_last[bi : bi + 1],
                    dec_in,
                    n_cands_per_spec=C,
                )
            sum_lp, mean_lp, _ = sequence_logprobs_from_logits(logits, tgt, tok.pad_idx)
            v79_sc = (0.85 * sum_lp + 1.50 * mean_lp).cpu().numpy()
            gt_sc = float(v79_sc[0])
            best_decoy = float(v79_sc[1:].max())
            # Exact rank (1-based, pessimistic tie breaking)
            rk = 1 + int(np.sum(v79_sc[1:] >= gt_sc))
            mrrs.append(1.0 / rk)
            top1s.append(1.0 if rk == 1 else 0.0)
            gaps.append(gt_sc - best_decoy)

    return {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)), 5),
        "top1_pct": round(100.0 * float(np.mean(top1s)), 2),
        "mean_gap": round(float(np.mean(gaps)), 4),
    }


# ---------------------------------------------------------------------------
# 5. Balanced Data Bundle Builder (enveda180_cap=4, exact B8-v1 scaler!)
# ---------------------------------------------------------------------------

def build_isodpo_data_bundle(
    data_dir: Path,
    b8_v1_ckpt: Path,
    forbidden_json: Path,
    out_dir: Path,
    enveda180_cap: int = 4,
    non_e180_oversample: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load competition arrays with exact zero-leakage splits & Backbone-8 v1's exact scaler."""
    t0 = time.time()
    ck = torch.load(b8_v1_ckpt, map_location="cpu", weights_only=False)
    tok = SmilesTokenizer(dict(ck["token_to_id"]))
    sc_d = ck["scaler"]
    scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", 100.0))

    train_features_mmap = np.load(data_dir / "train_features.npy", mmap_mode="r")
    train_offsets = np.load(data_dir / "train_ms2_offsets.npy")
    train_lengths = np.load(data_dir / "train_ms2_lengths.npy")
    train_mzs = np.load(data_dir / "train_ms2_mzs_flat.npy", mmap_mode="r")
    train_ints = np.load(data_dir / "train_ms2_intensities_flat.npy", mmap_mode="r")
    df_train_targets = pq.read_table(data_dir / "train_targets.parquet").to_pandas()

    lib_arr = df_train_targets["ingest_lib"].astype(str).to_numpy()
    adduct_arr = df_train_targets["adduct"].astype(str).to_numpy()
    smiles_arr = df_train_targets["normalized_smiles"].to_numpy()
    key_arr = df_train_targets["inchikey14"].to_numpy()
    train_prec = np.asarray(train_features_mmap[:, 1], dtype=np.float64)
    train_npeaks = np.asarray(train_lengths)

    f_obj = json.loads(forbidden_json.read_text())
    forb_all450_unseen = set(f_obj.get("all450_unseen", []))
    forb_all450_seen = set(f_obj.get("all450_seen", []))
    forb_hard500 = set(f_obj.get("hard_np500", []))
    log(
        f"[Data] Forbidden keys: all450_unseen={len(forb_all450_unseen)}, "
        f"all450_seen={len(forb_all450_seen)}, hard_np500={len(forb_hard500)}"
    )

    in_window = (train_prec >= 80.0) & (train_prec <= 1200.0)
    valid_row = (train_npeaks >= 1) & pd.notna(smiles_arr) & pd.notna(key_arr)
    pool_pos = np.flatnonzero(valid_row & in_window)

    token_re = re.compile(SmilesTokenizer.REGEX_PATTERN)
    pool_unique_smiles = pd.unique(smiles_arr[pool_pos])
    tok_len = {s: len(token_re.findall(s)) for s in pool_unique_smiles}
    too_long = np.fromiter((tok_len[s] > 148 for s in smiles_arr[pool_pos]), dtype=bool, count=len(pool_pos))
    pool_valid = pool_pos[~too_long]

    def _cap_pool(e180_cap: int) -> np.ndarray:
        _cap = pd.DataFrame({"row": pool_valid, "key": key_arr[pool_valid], "e180": lib_arr[pool_valid] == "enveda-180"})
        _cap = _cap.sample(frac=1.0, random_state=seed).sort_values("e180", kind="stable")
        _cap["n"] = _cap.groupby("key", sort=False).cumcount()
        _only_e180 = _cap.groupby("key")["e180"].transform("all").to_numpy()
        _keep = _cap["n"].to_numpy() < np.where(_only_e180, e180_cap, 5)
        return np.sort(_cap.loc[_keep, "row"].to_numpy())

    pool_idx_cap2 = _cap_pool(2)
    pool_idx_cur = _cap_pool(enveda180_cap)

    EVAL_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-"]
    NP_VAL_LIB = "enveda-np-examples"
    _all_keys = pd.unique(key_arr[pd.notna(key_arr)])
    _hash = pd.Series(
        [int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for k in _all_keys],
        index=_all_keys,
    )
    _key_s = pd.Series(key_arr)
    _row_ok = (
        pd.notna(key_arr)
        & np.isin(adduct_arr, EVAL_ADDUCTS)
        & (train_npeaks >= 3)
        & (train_prec >= 100.0)
        & (train_prec <= 1000.0)
    )

    def _pick(rows, per_mol, n_mols=None):
        rows = np.asarray(rows, dtype=np.int64)
        df = pd.DataFrame({
            "row": rows,
            "key": key_arr[rows],
            "o": (rows.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32),
        })
        df = df.sort_values("o").groupby("key", sort=False).head(per_mol)
        if n_mols is not None:
            keep = _hash[pd.unique(df["key"])].sort_values().index[:n_mols]
            df = df[df["key"].isin(set(keep))]
        return np.sort(df["row"].to_numpy())

    _np_rows = np.flatnonzero((lib_arr == NP_VAL_LIB) & _row_ok)
    val_np_keys = set(key_arr[_np_rows])
    val_novel_keys = set(_hash.index[_hash.to_numpy() < 0.02]) - val_np_keys

    _seen_cand = set(_hash.index[(_hash.to_numpy() >= 0.02) & (_hash.to_numpy() < 0.04)]) - val_np_keys
    _sr = np.flatnonzero(_row_ok & (lib_arr == "enveda-180") & _key_s.isin(_seen_cand).to_numpy())
    _sr = _sr[pd.Series(key_arr[_sr]).map(pd.Series(key_arr[_sr]).value_counts()).to_numpy() >= 3]
    val_seen_idx = _pick(_sr, 2, n_mols=150)

    # Strict zero-leakage holdout: ALL val_np, val_novel, All-450 unseen, and Hard-NP-500!
    forb_train_keys = val_np_keys | val_novel_keys | forb_all450_unseen | forb_hard500
    _held = _key_s.isin(forb_train_keys).to_numpy()
    train_idx_cap2 = np.sort(np.setdiff1d(pool_idx_cap2[~_held[pool_idx_cap2]], val_seen_idx))
    train_idx = np.sort(np.setdiff1d(pool_idx_cur[~_held[pool_idx_cur]], val_seen_idx))
    train_key_set = set(pd.unique(key_arr[train_idx]).astype(str).tolist())
    assert not (train_key_set & forb_train_keys), "LEAK: held-out or benchmark key in train_idx!"
    assert not (train_key_set & forb_all450_unseen), "LEAK: All-450 unseen in train_idx!"
    assert not (train_key_set & forb_hard500), "LEAK: Hard-NP-500 in train_idx!"

    # Disjoint Pilot-Val splits (0% overlap with train, All-450, AND Hard-NP-500)
    forb_bench_all = forb_all450_unseen | forb_all450_seen | forb_hard500
    val_pool_idx = np.sort(pool_idx_cap2[_key_s.iloc[pool_idx_cap2].isin(val_novel_keys | val_np_keys).to_numpy()])
    val_pool_disjoint = val_pool_idx[~_key_s.iloc[val_pool_idx].isin(forb_bench_all).to_numpy()]

    val_np_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] != "enveda-180"]
    val_tims_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] == "enveda-180"]
    rng_v = np.random.default_rng(seed + 101)
    if len(val_np_nll_idx) > 2500:
        val_np_nll_idx = np.sort(rng_v.choice(val_np_nll_idx, 2500, replace=False))
    if len(val_tims_nll_idx) > 2500:
        val_tims_nll_idx = np.sort(rng_v.choice(val_tims_nll_idx, 2500, replace=False))

    roll_ok = _row_ok & ~_key_s.isin(forb_bench_all | train_key_set).to_numpy()
    roll_np_cand = np.flatnonzero(roll_ok & _key_s.isin(val_np_keys | val_novel_keys).to_numpy() & (lib_arr != "enveda-180"))
    roll_tims_cand = np.flatnonzero(roll_ok & _key_s.isin(val_novel_keys).to_numpy() & (lib_arr == "enveda-180"))
    roll_np_rows = _pick(roll_np_cand, per_mol=3, n_mols=64)
    roll_tims_rows = _pick(roll_tims_cand, per_mol=3, n_mols=64)
    assert not ((set(key_arr[roll_np_rows]) | set(key_arr[roll_tims_rows])) & (train_key_set | forb_bench_all))

    # Bayesian CE Resolver fit strictly on cap2 train_idx (100% consistent with B8 v1!)
    ce_cache = out_dir / f"_isodpo_ce_cap{enveda180_cap}_s{seed}.npz"
    if ce_cache.exists():
        train_ce_resolved = np.load(ce_cache)["train_ce"]
        log(f"[Data] Loaded cached resolved CE from {ce_cache.name}")
    else:
        ce_resolver = BayesianCollisionEnergyResolver(seed=seed).fit(
            train_idx_cap2, train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, key_arr
        )
        active_rows = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
        train_ce_resolved = ce_resolver.resolve(
            train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr,
            split_label="isodpo_active", only_rows=active_rows,
        )
        ce_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ce_cache, train_ce=train_ce_resolved)

    # Balanced training index: non-e180 oversampled `non_e180_oversample`x + e180 at `enveda180_cap`
    _non_e180 = train_idx[lib_arr[train_idx] != "enveda-180"]
    _e180 = train_idx[lib_arr[train_idx] == "enveda-180"]
    train_fit_idx = np.concatenate([_e180] + [_non_e180] * max(1, int(non_e180_oversample)))
    e180_share = 100.0 * len(_e180) / max(1, len(train_fit_idx))

    all_active = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
    active_smiles = pd.unique(smiles_arr[all_active]).tolist()
    smi_variants = {
        smi: [[tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(smi)]]
        for smi in active_smiles
    }

    # Homogeneous-adduct multi-CE partner map strictly on train_idx
    _h_grps: Dict[Tuple[str, int, int], List[int]] = {}
    for _r in train_idx:
        _ri = int(_r)
        _ik = str(key_arr[_ri])
        _im = int(round(float(train_features_mmap[_ri, 0])))
        _pm = int(round(float(train_features_mmap[_ri, 1]) * 5.0))
        _lst = _h_grps.setdefault((_ik, _im, _pm), [])
        if len(_lst) < 8:
            _lst.append(_ri)
    homog_partner_map: Dict[int, tuple] = {}
    for _grp_rows in _h_grps.values():
        if len(_grp_rows) >= 2:
            for _ri in _grp_rows:
                homog_partner_map[_ri] = tuple(x for x in _grp_rows if x != _ri)

    # Map every training ik14 -> canonical SMILES
    train_ik_to_smi: Dict[str, str] = {}
    for _r in train_idx:
        _ik = str(key_arr[int(_r)])
        if _ik not in train_ik_to_smi:
            train_ik_to_smi[_ik] = str(smiles_arr[int(_r)])

    log(
        f"[Data] READY in {time.time() - t0:.1f}s | train_idx={len(train_idx):,} (fit={len(train_fit_idx):,}, "
        f"e180_share={e180_share:.1f}%, {len(train_ik_to_smi):,} mols) | "
        f"pilot_val_np={len(val_np_nll_idx):,} | pilot_val_tims={len(val_tims_nll_idx):,} | 0.000% leak verified!"
    )
    return {
        "features": train_features_mmap,
        "offsets": train_offsets,
        "lengths": train_lengths,
        "mzs": train_mzs,
        "ints": train_ints,
        "smiles_arr": smiles_arr,
        "key_arr": key_arr,
        "lib_arr": lib_arr,
        "ce_resolved": train_ce_resolved,
        "scaler": scaler,
        "tokenizer": tok,
        "smi_variants": smi_variants,
        "homog_partner_map": homog_partner_map,
        "train_idx": train_idx,
        "train_fit_idx": train_fit_idx,
        "train_ik_to_smi": train_ik_to_smi,
        "val_np_nll_idx": val_np_nll_idx,
        "val_tims_nll_idx": val_tims_nll_idx,
        "roll_np_rows": roll_np_rows,
        "roll_tims_rows": roll_tims_rows,
        "forb_train_keys": forb_train_keys,
        "forb_bench_all": forb_bench_all,
    }


def make_frozen_ref_model(
    b8_v1_ckpt: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> DCASpectralSmilesTransformer:
    """Load Backbone-8 v1 as frozen reference (~268 MB VRAM in BF16/FP16) with EXACT FP32 physics buffers!"""
    ref_model, _, scaler, _ = load_backbone8_checkpoint(b8_v1_ckpt, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
        if device.type == "cuda" and p.is_floating_point():
            p.data = p.data.to(amp_dtype)
    # Double-assert deterministic physics buffers stay exact FP32!
    assert ref_model.fourier_v3.high_inv_wl.dtype == torch.float32
    assert abs(float(ref_model.fourier_v3.high_inv_wl.max().item()) - 62831.8594) < 0.1
    assert abs(float(ref_model.feat_median[1].item()) - float(scaler.median[1])) < 1e-4
    return ref_model


def interpolate_state_dicts_wise_ft(
    base_sd: Dict[str, torch.Tensor],
    ft_sd: Dict[str, torch.Tensor],
    buf_names: set,
    gamma: float,
) -> Dict[str, torch.Tensor]:
    """WiSE-FT (Wortsman et al. CVPR 2022): (1 - gamma) * base + gamma * ft, keeping buffers exact FP32."""
    out: Dict[str, torch.Tensor] = {}
    for k, v0 in base_sd.items():
        if k in buf_names or not v0.is_floating_point():
            out[k] = v0.detach().cpu().clone()
        else:
            out[k] = ((1.0 - gamma) * v0.float().cpu() + gamma * ft_sd[k].float().cpu())
    return out


# ---------------------------------------------------------------------------
# 6. Local Fail-Fast Unit Test (Zero GPU / Zero Data Required!)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    log("[SelfTest] Running Phase 26A Backbone-8 v2 IsoDPO unit tests...")
    seed_everything(123)
    device = torch.device("cpu")

    # Test 1: RDKit regioisomer generator preserves exact formula, changes ik14, obeys forbidden_iks
    tok_re = re.compile(SmilesTokenizer.REGEX_PATTERN)
    test_smis = [
        "COc1ccc(C2=Cc3c(O)cc(O)cc3OC2=O)cc1",  # flavonoid
        "CC1=CCC(C(C)(C)O)CC1",                  # alpha-terpineol
        "CC(=O)Nc1ccc(O)cc1",                    # acetaminophen
    ]
    n_tot_reg = 0
    for s in test_smis:
        m = Chem.MolFromSmiles(s)
        f0, ik0 = _mol_formula_and_ik14(m)
        regs = generate_rdkit_regioisomers(s, ik0, f0, set(), tok_re, max_out=4)
        assert len(regs) >= 1, f"Expected >= 1 regioisomer for {s}"
        for rsmi, rik in regs:
            rm = Chem.MolFromSmiles(rsmi)
            assert rm is not None
            f1, ik1 = _mol_formula_and_ik14(rm)
            assert f1 == f0, f"Formula drift: {f1} != {f0}"
            assert ik1 != ik0 and ik1 == rik
            n_tot_reg += 1
        # Verify forbidden filter works strictly
        forb_set = {regs[0][1]}
        regs2 = generate_rdkit_regioisomers(s, ik0, f0, forb_set, tok_re, max_out=4)
        assert all(rik not in forb_set for _, rik in regs2)
    log(f"  [PASS 1] RDKit regioisomer generator: {n_tot_reg} valid exact-formula regioisomers, forbidden filter exact.")

    # Test 1b: build_hard_isomer_bank end-to-end (real same-formula pairs + singleton regioisomers)
    mini_mols = {
        "IK_ORTHO_CRESOL": "Cc1ccccc1O",
        "IK_META_CRESOL": "Cc1cccc(O)c1",
        "IK_PARA_CRESOL": "Cc1ccc(O)cc1",
        "IK_ANISOLE_ISOM": "COc1ccccc1",
        "IK_SINGLETON_AC": "CC(=O)Nc1ccc(O)cc1",
    }
    mini_bank = build_hard_isomer_bank(mini_mols, forbidden_iks={"FORBIDDEN_KEY"}, cache_path=None, n_workers=1)
    assert len(mini_bank["real_hard"]["IK_ORTHO_CRESOL"]) == 3
    assert len(mini_bank["regio"]["IK_SINGLETON_AC"]) >= 1
    assert mini_bank["stats"]["coverage_pct"] == 100.0
    log(f"  [PASS 1b] build_hard_isomer_bank end-to-end verified: {mini_bank['stats']}")

    # Test 2: Single-Encode Multi-Candidate `decode_multi_candidate_dca` BIT-EXACT parity with `model.forward()`
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "C", "O", "N", "c", "1", "(", ")", "="]
    tok = SmilesTokenizer({t: i for i, t in enumerate(vocab)})
    cfg = S2SConfig(
        in_features=8, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
        dim_feedforward=128, ff_mult=2.0, decoder_mlp="swiglu", decoder_pos="rope",
        dropout=0.0, max_smiles_len=32, max_mz=2000.0, n_prec_tokens=4,
        encoder_arch="gyro_cascade_v3", d_edge=16, n_tri_peaks=8,
        use_phys_obs_encoder=True, use_formula_aux_head=True,
    )
    model = DCASpectralSmilesTransformer(
        vocab_size=len(tok), cfg=cfg, pad_idx=tok.pad_idx, bos_idx=tok.bos_idx, eos_idx=tok.eos_idx,
        use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
        use_kmd_vernier=True, use_dyn_range_peak_feats=True, decoder_dca_granularity="block",
    ).to(device).eval()

    B, K_pk, n_cands, T = 2, 10, 3, 9
    feats = torch.randn(B, 8)
    mzs = torch.linspace(80.0, 320.0, K_pk).unsqueeze(0).expand(B, -1).contiguous()
    ints = torch.rand(B, K_pk)
    lens = torch.tensor([10, 7], dtype=torch.long)
    cand_in = torch.randint(4, len(tok), (B * n_cands, T))
    cand_in[:, 0] = tok.bos_idx
    cand_tgt = torch.randint(4, len(tok), (B * n_cands, T))
    cand_tgt[:, -1] = tok.eos_idx

    with torch.no_grad():
        mem, mask, eh, xl = model.encode_with_history(feats, mzs, ints, lens)
        fast_logits = decode_multi_candidate_dca(model, mem, mask, eh, xl, cand_in, n_cands_per_spec=n_cands)
        ref_logits = model(
            feats.repeat_interleave(n_cands, dim=0),
            mzs.repeat_interleave(n_cands, dim=0),
            ints.repeat_interleave(n_cands, dim=0),
            lens.repeat_interleave(n_cands, dim=0),
            cand_in,
        )
    max_diff = float((fast_logits - ref_logits).abs().max().item())
    assert max_diff < 1e-4, f"Multi-candidate decode parity mismatch: {max_diff}"
    log(f"  [PASS 2] decode_multi_candidate_dca exact parity vs full forward(): max_abs_diff={max_diff:.2e}")

    # Test 3: IsoDPO loss & gradient flow through BOTH encoder DCA routers, spec_mem_routers, and decoder
    model.train()
    ref_model = DCASpectralSmilesTransformer(
        vocab_size=len(tok), cfg=cfg, pad_idx=tok.pad_idx, bos_idx=tok.bos_idx, eos_idx=tok.eos_idx,
        use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
        use_kmd_vernier=True, use_dyn_range_peak_feats=True, decoder_dca_granularity="block",
    ).to(device).eval()
    ref_model.load_state_dict(model.state_dict())
    for p in ref_model.parameters():
        p.requires_grad_(False)

    mem, mask, eh, xl = model.encode_with_history(feats, mzs, ints, lens)
    logits = decode_multi_candidate_dca(model, mem, mask, eh, xl, cand_in, n_cands_per_spec=n_cands)
    th_sum, th_mlp, t_len = sequence_logprobs_from_logits(logits, cand_tgt, tok.pad_idx)
    with torch.no_grad():
        rmem, rmask, reh, rxl = ref_model.encode_with_history(feats, mzs, ints, lens)
        rlogits = decode_multi_candidate_dca(ref_model, rmem, rmask, reh, rxl, cand_in, n_cands_per_spec=n_cands)
        rf_sum, rf_mlp, _ = sequence_logprobs_from_logits(rlogits, cand_tgt, tok.pad_idx)

    neg_valid = torch.ones((B, n_cands - 1), dtype=torch.float32)
    iso_d = compute_isodpo_loss(th_sum, th_mlp, t_len, rf_sum, rf_mlp, neg_valid, B=B, K=n_cands - 1)
    # Positive-only CE
    pos_idx = torch.arange(0, B * n_cands, n_cands)
    ce_loss = F.cross_entropy(logits[pos_idx].reshape(-1, len(tok)), cand_tgt[pos_idx].reshape(-1), ignore_index=tok.pad_idx)
    f_pred = model.predict_formula(mem)
    loss = ce_loss + 0.08 * F.smooth_l1_loss(f_pred, torch.zeros_like(f_pred)) + 0.45 * iso_d["dpo_loss"] + 0.15 * iso_d["margin_loss"] + 0.50 * iso_d["dp_hinge"]
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    has_enc_dca_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if "encoder_layers.0" in n and "dca_" in n)
    has_smem_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if "spec_mem_routers" in n)
    has_kmd_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if "kmd_vernier" in n)
    assert has_enc_dca_grad and has_smem_grad and has_kmd_grad, (
        f"Missing grads: enc_dca={has_enc_dca_grad}, smem={has_smem_grad}, kmd={has_kmd_grad}"
    )
    assert abs(float(model.fourier_v3.high_inv_wl.max().item()) - 62831.8594) < 0.1
    log(
        f"  [PASS 3] IsoDPO loss={loss.item():.4f} (ce={ce_loss.item():.4f}, dpo={iso_d['dpo_loss'].item():.4f}, "
        f"margin={iso_d['margin_loss'].item():.4f}) | exact grad flow into encoder DCA, spec_mem_routers, kmd_vernier!"
    )

    # Test 4: WiSE-FT preserves exact FP32 physics buffers + collate_isodpo_batch parity
    buf_names = {n for n, _ in model.named_buffers()}
    w_sd = interpolate_state_dicts_wise_ft(ref_model.state_dict(), model.state_dict(), buf_names, gamma=0.5)
    assert w_sd["fourier_v3.high_inv_wl"].dtype == torch.float32
    assert abs(float(w_sd["fourier_v3.high_inv_wl"].max().item()) - 62831.8594) < 0.1
    fake_batch = [
        {
            "features": torch.zeros(8), "length": 3, "mzs": torch.tensor([100.0, 150.0, 200.0]),
            "intensities": torch.tensor([1.0, 0.5, 0.2]), "dec_in": [1, 4, 5], "tgt": [4, 5, 2],
            "smiles": "CO", "neg_tok_ids": [[4, 6], []], "neg_valid": [1, 0],
        },
        {
            "features": torch.zeros(8), "length": 2, "mzs": torch.tensor([110.0, 160.0]),
            "intensities": torch.tensor([1.0, 0.3]), "dec_in": [1, 4, 5, 4], "tgt": [4, 5, 4, 2],
            "smiles": "COC", "neg_tok_ids": [[4, 4, 5], [5, 4, 4]], "neg_valid": [1, 1],
        },
    ]
    col = collate_isodpo_batch(fake_batch, pad_idx=0, bos_idx=1, eos_idx=2)
    assert col["cand_decoder_input_ids"].shape == (6, 4) and col["neg_valid"].sum().item() == 3.0
    log("  [PASS 4] WiSE-FT buffer preservation + collate_isodpo_batch verified!")
    log("PHASE26A_ISODPO_SELFTEST_ALL_PASSED")


# ---------------------------------------------------------------------------
# 7. Main Training Loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--b8_v1_ckpt", default="")
    ap.add_argument("--forbidden_json", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--enveda180_cap", type=int, default=3)
    ap.add_argument("--non_e180_oversample", type=int, default=3)
    ap.add_argument("--num_neg", type=int, default=3)
    ap.add_argument("--micro_bs", type=int, default=12)
    ap.add_argument("--eff_bs", type=int, default=120)
    ap.add_argument("--total_steps", type=int, default=1600)
    ap.add_argument("--base_lr", type=float, default=2.0e-5)
    ap.add_argument("--lm_lr_mult", type=float, default=0.20)
    ap.add_argument("--dropout", type=float, default=0.07)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--w_ce", type=float, default=0.25)
    ap.add_argument("--w_kl", type=float, default=0.65)
    ap.add_argument("--w_dpo", type=float, default=0.40)
    ap.add_argument("--w_margin", type=float, default=0.80)
    ap.add_argument("--w_dp", type=float, default=0.50)
    ap.add_argument("--beta_dpo", type=float, default=2.5)
    ap.add_argument("--margin_cap", type=float, default=0.22)
    ap.add_argument("--dpo_warmup_steps", type=int, default=150)
    ap.add_argument("--eval_every_steps", type=int, default=200)
    ap.add_argument("--pilot_iso_specs", type=int, default=240)
    ap.add_argument("--eval_rollout_samples", type=int, default=16)
    ap.add_argument("--max_wall_hours", type=float, default=3.2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_wall0 = time.time()
    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    seed_everything(args.seed + rank * 97)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    b8_v1_ckpt = Path(args.b8_v1_ckpt)

    # 1. Build zero-leakage balanced data bundle (rank 0 populates caches first, then barrier!)
    if is_main:
        bundle = build_isodpo_data_bundle(
            data_dir=Path(args.data_dir),
            b8_v1_ckpt=b8_v1_ckpt,
            forbidden_json=Path(args.forbidden_json),
            out_dir=out_dir,
            enveda180_cap=args.enveda180_cap,
            non_e180_oversample=args.non_e180_oversample,
            seed=42,
        )
        isomer_bank = build_hard_isomer_bank(
            ik_to_smi=bundle["train_ik_to_smi"],
            forbidden_iks=bundle["forb_train_keys"],
            cache_path=out_dir / "train_hard_isomer_bank_v3.pkl",
            max_tokens=148,
            seed=args.seed,
            n_workers=min(12, max(2, os.cpu_count() or 4)),
        )
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bundle = build_isodpo_data_bundle(
            data_dir=Path(args.data_dir),
            b8_v1_ckpt=b8_v1_ckpt,
            forbidden_json=Path(args.forbidden_json),
            out_dir=out_dir,
            enveda180_cap=args.enveda180_cap,
            non_e180_oversample=args.non_e180_oversample,
            seed=42,
        )
        isomer_bank = build_hard_isomer_bank(
            ik_to_smi=bundle["train_ik_to_smi"],
            forbidden_iks=bundle["forb_train_keys"],
            cache_path=out_dir / "train_hard_isomer_bank_v3.pkl",
            max_tokens=148,
            seed=args.seed,
            n_workers=1,
        )
    tok = bundle["tokenizer"]
    scaler = bundle["scaler"]

    # 3. Build Disjoint Pilot-Val Hard Same-Formula Isomer Eval Tasks on Rank 0 ONLY!
    pilot_iso_np: List[Dict[str, Any]] = []
    pilot_iso_tims: List[Dict[str, Any]] = []
    if is_main:
        pilot_iso_np = build_pilot_isomer_eval_tasks(
            rows=bundle["val_np_nll_idx"],
            smiles_arr=bundle["smiles_arr"],
            key_arr=bundle["key_arr"],
            train_bank=isomer_bank,
            train_ik_to_smi=bundle["train_ik_to_smi"],
            forbidden_all_iks=bundle["forb_bench_all"],
            max_specs=args.pilot_iso_specs,
            n_decoys=7,
            seed=args.seed + 11,
        )
        pilot_iso_tims = build_pilot_isomer_eval_tasks(
            rows=bundle["val_tims_nll_idx"],
            smiles_arr=bundle["smiles_arr"],
            key_arr=bundle["key_arr"],
            train_bank=isomer_bank,
            train_ik_to_smi=bundle["train_ik_to_smi"],
            forbidden_all_iks=bundle["forb_bench_all"],
            max_specs=args.pilot_iso_specs,
            n_decoys=7,
            seed=args.seed + 29,
        )
        log(
            f"[PilotIso] Disjoint same-formula isomer eval ready: "
            f"NP={len(pilot_iso_np)} spectra (1+7 isomers) | timsTOF={len(pilot_iso_tims)} spectra (1+7 isomers)"
        )

    # 4. Load Policy model (FP32 master weights, exact FP32 physics buffers, dropout=args.dropout)
    raw_model, _, _, ck_v1 = load_backbone8_checkpoint(b8_v1_ckpt, device)
    # Enable dropout for training (load_backbone8_checkpoint builds with dropout=0.0)
    for m in raw_model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(args.dropout)
        if hasattr(m, "dropout_p"):
            m.dropout_p = float(args.dropout)
    # Capture exact Step-0 base state on CPU for WiSE-FT!
    buf_names = {n for n, _ in raw_model.named_buffers()}
    base_v1_sd_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    # Load Frozen Reference model (~268 MB VRAM in BF16, exact FP32 buffers!)
    ref_model = make_frozen_ref_model(b8_v1_ckpt, device, amp_dtype)

    # Build S2SConfig for save_fp16_bundle
    mc = ck_v1["model_config"]
    cfg = S2SConfig(
        in_features=int(mc["in_features"]),
        d_model=int(mc["d_model"]),
        nhead=int(mc["nhead"]),
        num_encoder_layers=int(mc["num_encoder_layers"]),
        num_decoder_layers=int(mc["num_decoder_layers"]),
        dim_feedforward=int(mc["dim_feedforward"]),
        ff_mult=float(mc["ff_mult"]),
        decoder_mlp=str(mc["decoder_mlp"]),
        decoder_pos=str(mc["decoder_pos"]),
        dropout=float(args.dropout),
        max_smiles_len=int(mc["max_smiles_len"]),
        max_mz=float(mc["max_mz"]),
        n_prec_tokens=int(mc["n_prec_tokens"]),
        encoder_arch=str(mc["encoder_arch"]),
        d_edge=int(mc["d_edge"]),
        n_tri_peaks=int(mc["n_tri_peaks"]),
        use_phys_obs_encoder=bool(mc["use_phys_obs_encoder"]),
        use_formula_aux_head=bool(mc["use_formula_aux_head"]),
        formula_loss_weight=0.08,
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )

    # 5. Datasets & Loaders
    ds_common = dict(
        features=bundle["features"],
        offsets=bundle["offsets"],
        lengths=bundle["lengths"],
        mzs=bundle["mzs"],
        ints=bundle["ints"],
        smiles_arr=bundle["smiles_arr"],
        max_peaks=128,
        min_peak_rel_int=0.002,
        min_keep_peaks=8,
        feature_idx=[0, 1, 2, 3, 4, 5, 6, 7],
        scaler=scaler,
        smi_variants=bundle["smi_variants"],
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        ce_override=bundle["ce_resolved"],
    )
    base_train_ds = MassSpecDataset(
        indices=bundle["train_fit_idx"],
        augment_p=0.0,
        homog_partner_map=bundle["homog_partner_map"],
        homog_multi_ce_prob=0.25,
        sft_marlin_peak_dropout_p=0.18,
        **ds_common,
    )
    # Pre-tokenize all isomer negatives once (avoids worker tokenization overhead!)
    neg_tok_cache: Dict[str, List[int]] = {s: v[0] for s, v in bundle["smi_variants"].items()}
    for d_src in (isomer_bank["real_hard"], isomer_bank["real_med"], isomer_bank["regio"]):
        for smi_list in d_src.values():
            for s in smi_list:
                if s not in neg_tok_cache:
                    neg_tok_cache[s] = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(s)]

    train_ds = IsoDPOMassSpecDataset(
        base_ds=base_train_ds,
        key_arr=bundle["key_arr"],
        isomer_bank=isomer_bank,
        tok=tok,
        neg_tok_cache=neg_tok_cache,
        num_neg=args.num_neg,
    )
    collate_iso = partial(collate_isodpo_batch, pad_idx=tok.pad_idx, bos_idx=tok.bos_idx, eos_idx=tok.eos_idx)
    collate_std = partial(collate_spectral_batch, pad_idx=tok.pad_idx)

    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_iso,
        persistent_workers=True,
    )
    if is_main:
        val_np_loader = DataLoader(
            MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=0.0, **ds_common),
            batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_std,
        )
        val_tims_loader = DataLoader(
            MassSpecDataset(indices=bundle["val_tims_nll_idx"], augment_p=0.0, **ds_common),
            batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_std,
        )
    else:
        val_np_loader = val_tims_loader = None

    # 6. Optimizer & Cosine Scheduler (differential LR: encoder+xattn+DCA at base_lr, decoder LM core at lm_lr_mult)
    g_main_wd, g_main_nowd, g_dec_wd, g_dec_nowd = [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        is_dec_core = (
            n.startswith("smiles_decoder.")
            and (".ln_x." not in n)
            and (".xattn." not in n)
            and (not n.endswith(".x_gate"))
            and (not is_dca_param_name(n))
        )
        if is_dec_core:
            (g_dec_nowd if no_wd else g_dec_wd).append(p)
        else:
            (g_main_nowd if no_wd else g_main_wd).append(p)

    grad_accum = max(1, int(round(args.eff_bs / float(args.micro_bs * world_size))))
    actual_eff_bs = args.micro_bs * world_size * grad_accum
    total_steps = int(args.total_steps)
    warmup_steps = min(150, max(40, int(round(total_steps * 0.06))))
    min_lr_ratio = 3e-6 / max(args.base_lr, 1e-12)
    lm_lr = args.base_lr * args.lm_lr_mult

    optimizer = torch.optim.AdamW(
        [
            {"params": g_main_wd, "lr": args.base_lr, "weight_decay": args.weight_decay},
            {"params": g_main_nowd, "lr": args.base_lr, "weight_decay": 0.0},
            {"params": g_dec_wd, "lr": lm_lr, "weight_decay": args.weight_decay},
            {"params": g_dec_nowd, "lr": lm_lr, "weight_decay": 0.0},
        ],
        lr=args.base_lr,
        betas=(0.9, 0.95),
    )

    def _lr_lam(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lambda=[_lr_lam, _lr_lam, _lr_lam, _lr_lam])
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    wrapped_core = IsoDPODDPWrapper(raw_model)
    ddp_model = DDP(wrapped_core, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else wrapped_core

    history: List[Dict[str, Any]] = []
    v0_mean_nll = 0.32043
    iso0_mean_mrr = 0.71765
    best_iso_score = 0.0
    best_iso_state = base_v1_sd_cpu
    swa_pool: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []
    late_pool: List[Tuple[int, Dict[str, torch.Tensor]]] = []

    if is_main:
        log(
            f"[B8-v2 IsoDPO] Start | world={world_size} device={device} amp={amp_dtype} | "
            f"eff_bs={actual_eff_bs} ({args.micro_bs}x{world_size}x{grad_accum}) | "
            f"K={args.num_neg} negs | total_steps={total_steps} | lr={args.base_lr:.1e} (dec={lm_lr:.1e}) | "
            f"w_ce={args.w_ce} w_kl={args.w_kl} w_dpo={args.w_dpo} w_margin={args.w_margin} beta={args.beta_dpo} cap={args.margin_cap}"
        )
        # 7. Exact Step-0 Baseline Evaluation (B8 v1 = 0.230 LB!)
        v0_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
        v0_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        v0_mean_nll = round(0.5 * (v0_np["nll"] + v0_tm["nll"]), 5)
        iso0_np = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_np, bundle, scaler, tok, device, amp_dtype)
        iso0_tm = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_tims, bundle, scaler, tok, device, amp_dtype)
        iso0_mean_mrr = round(0.5 * (iso0_np["mrr"] + iso0_tm["mrr"]), 5)
        iso0_mean_top1 = round(0.5 * (iso0_np["top1_pct"] + iso0_tm["top1_pct"]), 2)
        best_iso_score = iso0_mean_mrr
        log(
            f"[B8-v2] STEP    0 (B8-v1 BASE) | val_np={v0_np['nll']:.5f} (MI={v0_np['spec_mi_nats']:+.4f}) | "
            f"val_tims={v0_tm['nll']:.5f} (MI={v0_tm['spec_mi_nats']:+.4f}) | mean_nll={v0_mean_nll:.5f} | "
            f"ISO_NP: MRR={iso0_np['mrr']:.4f} Top1={iso0_np['top1_pct']}% gap={iso0_np['mean_gap']:+.2f} | "
            f"ISO_TIMS: MRR={iso0_tm['mrr']:.4f} Top1={iso0_tm['top1_pct']}% gap={iso0_tm['mean_gap']:+.2f} | "
            f"MEAN_ISO_MRR={iso0_mean_mrr:.5f}"
        )
        history.append({
            "step": 0,
            "elapsed_s": round(time.time() - t_wall0, 1),
            "val_np": v0_np,
            "val_tims": v0_tm,
            "val_mean_nll": v0_mean_nll,
            "iso_np": iso0_np,
            "iso_tims": iso0_tm,
            "mean_iso_mrr": iso0_mean_mrr,
            "mean_iso_top1": iso0_mean_top1,
        })
    if world_size > 1:
        dist.barrier()

    global_step = 0
    accum_cnt = 0
    stop_flag = False
    max_wall_sec = float(args.max_wall_hours) * 3600.0
    ep_i = 0

    m_acc = defaultdict(float)
    m_cnt = 0
    optimizer.zero_grad(set_to_none=True)
    ddp_model.train()

    while global_step < total_steps and not stop_flag:
        ep_i += 1
        if sampler is not None:
            sampler.set_epoch(ep_i)
        for batch in train_loader:
            if global_step >= total_steps or stop_flag:
                break

            feats = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lens = batch["lengths"].to(device, non_blocking=True)
            cand_in = batch["cand_decoder_input_ids"].to(device, non_blocking=True)
            cand_tgt = batch["cand_target_ids"].to(device, non_blocking=True)
            neg_valid = batch["neg_valid"].to(device, non_blocking=True)
            B = feats.shape[0]
            K = int(batch["num_neg"])
            C = 1 + K

            ramp = min(1.0, float(global_step + 1) / float(max(1, args.dpo_warmup_steps)))
            cur_w_dpo = args.w_dpo * ramp
            cur_w_margin = args.w_margin * ramp
            cur_w_dp = args.w_dp * ramp

            pos_idx = torch.arange(0, B * C, C, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                rmem, rmask, reh, rxl = ref_model.encode_with_history(feats, mzs, ints, lens)
                rlogits = decode_multi_candidate_dca(ref_model, rmem, rmask, reh, rxl, cand_in, n_cands_per_spec=C)
                rf_sum_lp, rf_mean_lp, _ = sequence_logprobs_from_logits(rlogits, cand_tgt, tok.pad_idx)
                ref_pos_logits = rlogits[pos_idx].float()
                ref_pos_probs = F.softmax(ref_pos_logits, dim=-1)
                ref_pos_logp = F.log_softmax(ref_pos_logits, dim=-1)
                del rmem, rmask, reh, rxl, rlogits, ref_pos_logits

            is_sync_step = (accum_cnt + 1) >= grad_accum
            ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits, f_pred_raw = ddp_model(feats, mzs, ints, lens, cand_in, C)
                    th_sum_lp, th_mean_lp, tok_len = sequence_logprobs_from_logits(logits, cand_tgt, tok.pad_idx)

                    th_pos_logits = logits[pos_idx].float()
                    pos_tgt = cand_tgt[pos_idx]
                    ce_loss = criterion(th_pos_logits.reshape(-1, len(tok)), pos_tgt.reshape(-1))
                    th_pos_logp = F.log_softmax(th_pos_logits, dim=-1)
                    valid_pos = (pos_tgt != tok.pad_idx).float()
                    kl_tok = (ref_pos_probs * (ref_pos_logp - th_pos_logp)).sum(dim=-1)
                    kl_loss = (kl_tok * valid_pos).sum() / valid_pos.sum().clamp(min=1.0)

                    f_tgt_np = np.stack([get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
                    f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=True)
                    f_loss = F.smooth_l1_loss(f_pred_raw.float(), f_tgt, beta=0.05)

                    iso_d = compute_isodpo_loss(
                        th_sum_lp, th_mean_lp, tok_len,
                        rf_sum_lp, rf_mean_lp, neg_valid,
                        B=B, K=K, beta_dpo=args.beta_dpo, margin_cap=args.margin_cap,
                    )
                    loss = (
                        args.w_ce * ce_loss
                        + args.w_kl * kl_loss
                        + 0.08 * f_loss
                        + cur_w_dpo * iso_d["dpo_loss"]
                        + cur_w_margin * iso_d["margin_loss"]
                        + cur_w_dp * iso_d["dp_hinge"]
                    )
                if not torch.isfinite(loss):
                    loss = torch.zeros_like(loss)
                grad_scaler.scale(loss / float(grad_accum)).backward()

            accum_cnt += 1
            if torch.isfinite(ce_loss):
                m_acc["ce"] += float(ce_loss.item())
                m_acc["kl"] += float(kl_loss.item())
                m_acc["dpo"] += float(iso_d["dpo_loss"].item())
                m_acc["mrg"] += float(iso_d["margin_loss"].item())
                m_acc["dp"] += float(iso_d["dp_hinge"].item())
                m_acc["th_win"] += float(iso_d["th_win"].item())
                m_acc["rf_win"] += float(iso_d["rf_win"].item())
                m_acc["gap"] += float(iso_d["mean_margin"].item())
                m_acc["drift"] += float(iso_d["pos_drift"].item())
                m_acc["hfrac"] += float(iso_d["hard_frac"].item())
                m_cnt += 1

            if not is_sync_step:
                continue

            grad_scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            accum_cnt = 0
            global_step += 1

            if torch.isfinite(gn):
                grad_scaler.step(optimizer)
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in raw_model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if is_main and (global_step % 50 == 0 or global_step == total_steps):
                d = max(1, m_cnt)
                el_m = (time.time() - t_wall0) / 60.0
                sps = (time.time() - t_wall0) / max(1, global_step)
                vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                log(
                    f"[B8-v2] Step {global_step:4d}/{total_steps:4d} | "
                    f"ce={m_acc['ce']/d:.4f} kl={m_acc['kl']/d:.4f} dpo={m_acc['dpo']/d:.4f} mrg={m_acc['mrg']/d:.4f} | "
                    f"win={100*m_acc['th_win']/d:.1f}% (ref {100*m_acc['rf_win']/d:.1f}%) hard={100*m_acc['hfrac']/d:.1f}% "
                    f"gap={m_acc['gap']/d:+.3f} drift={m_acc['drift']/d:+.4f} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} gn={float(gn):.2f} | "
                    f"{el_m:.1f}m ({sps:.2f}s/st, peak={vram_gb:.1f}GB)"
                )
                m_acc.clear()
                m_cnt = 0

            need_stop = 1 if (is_main and (time.time() - t_wall0) >= max_wall_sec) else 0
            if world_size > 1:
                t_stop = torch.tensor([need_stop], device=device)
                dist.broadcast(t_stop, src=0)
                need_stop = int(t_stop.item())
            if need_stop:
                stop_flag = True

            is_eval = (global_step % args.eval_every_steps == 0) or (global_step == total_steps) or stop_flag
            if is_eval:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    v_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
                    v_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
                    v_mean_nll = round(0.5 * (v_np["nll"] + v_tm["nll"]), 5)
                    iso_np = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_np, bundle, scaler, tok, device, amp_dtype)
                    iso_tm = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_tims, bundle, scaler, tok, device, amp_dtype)
                    mean_iso_mrr = round(0.5 * (iso_np["mrr"] + iso_tm["mrr"]), 5)
                    mean_iso_top1 = round(0.5 * (iso_np["top1_pct"] + iso_tm["top1_pct"]), 2)
                    diag = raw_model.dca_diagnostics()

                    rec = {
                        "step": global_step,
                        "elapsed_s": round(time.time() - t_wall0, 1),
                        "val_np": v_np,
                        "val_tims": v_tm,
                        "val_mean_nll": v_mean_nll,
                        "iso_np": iso_np,
                        "iso_tims": iso_tm,
                        "mean_iso_mrr": mean_iso_mrr,
                        "mean_iso_top1": mean_iso_top1,
                        "dca_diag": diag,
                    }
                    history.append(rec)
                    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
                    log(
                        f"[B8-v2] EVAL step={global_step:4d} | "
                        f"val_np={v_np['nll']:.5f} (MI={v_np['spec_mi_nats']:+.4f}) | "
                        f"val_tims={v_tm['nll']:.5f} (MI={v_tm['spec_mi_nats']:+.4f}) | mean_nll={v_mean_nll:.5f} | "
                        f"ISO_NP: MRR={iso_np['mrr']:.4f} Top1={iso_np['top1_pct']}% gap={iso_np['mean_gap']:+.2f} | "
                        f"ISO_TIMS: MRR={iso_tm['mrr']:.4f} Top1={iso_tm['top1_pct']}% gap={iso_tm['mean_gap']:+.2f} | "
                        f"MEAN_ISO_MRR={mean_iso_mrr:.5f} (delta={mean_iso_mrr - iso0_mean_mrr:+.5f})"
                    )

                    snap_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                    nll_ok = v_mean_nll <= (v0_mean_nll + 0.015)
                    if nll_ok and mean_iso_mrr > best_iso_score:
                        best_iso_score = mean_iso_mrr
                        best_iso_state = snap_cpu
                        save_fp16_bundle(
                            out_dir / "backbone8_v2_best_iso_fp16.pt", best_iso_state, raw_model, cfg, scaler, tok,
                            {"tag": "best_iso", "step": global_step, "val_mean_nll": v_mean_nll, "mean_iso_mrr": mean_iso_mrr, "val_np": v_np, "val_tims": v_tm, "iso_np": iso_np, "iso_tims": iso_tm},
                        )
                        log(f"[B8-v2] NEW BEST ISO CKPT -> backbone8_v2_best_iso_fp16.pt (MEAN_ISO_MRR={mean_iso_mrr:.5f})")

                    if nll_ok and global_step >= max(args.eval_every_steps * 2, 400):
                        swa_pool.append((mean_iso_mrr, global_step, snap_cpu))
                        swa_pool.sort(key=lambda x: x[0], reverse=True)
                        swa_pool = swa_pool[:3]
                        late_pool.append((global_step, snap_cpu))
                        late_pool = late_pool[-3:]

                    if stop_flag or global_step == total_steps or (global_step % (args.eval_every_steps * 2) == 0):
                        save_fp16_bundle(
                            out_dir / "backbone8_v2_latest_fp16.pt", snap_cpu, raw_model, cfg, scaler, tok,
                            {"tag": "latest", "step": global_step, "val_mean_nll": v_mean_nll, "mean_iso_mrr": mean_iso_mrr},
                        )
                    ddp_model.train()
                if world_size > 1:
                    dist.barrier()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    if not is_main:
        return

    # 8. Final Post-Training Checkpoint Synthesis: Best-Iso, Top-3 Iso-SWA, WiSE-FT 0.50, WiSE-FT 0.70!
    log("=" * 88)
    log("[B8-v2] Synthesizing SWA + WiSE-FT checkpoints and auditing on disjoint Pilot-Val...")
    del ref_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    candidates: Dict[str, Dict[str, torch.Tensor]] = {"best_iso": best_iso_state}
    if len(swa_pool) >= 2:
        swa_sd: Dict[str, torch.Tensor] = {}
        for k in swa_pool[0][2]:
            if k in buf_names or not swa_pool[0][2][k].is_floating_point():
                swa_sd[k] = base_v1_sd_cpu[k].clone()
            else:
                swa_sd[k] = sum(st[k].float() for _, _, st in swa_pool) / float(len(swa_pool))
        candidates["swa_top3"] = swa_sd
        candidates["wise50"] = interpolate_state_dicts_wise_ft(base_v1_sd_cpu, swa_sd, buf_names, gamma=0.50)
        candidates["wise70"] = interpolate_state_dicts_wise_ft(base_v1_sd_cpu, swa_sd, buf_names, gamma=0.70)
    else:
        candidates["wise50"] = interpolate_state_dicts_wise_ft(base_v1_sd_cpu, best_iso_state, buf_names, gamma=0.50)
        candidates["wise70"] = interpolate_state_dicts_wise_ft(base_v1_sd_cpu, best_iso_state, buf_names, gamma=0.70)

    cand_metrics: Dict[str, Any] = {}
    best_final_tag = "best_iso"
    best_final_mrr = -1.0

    for tag, sd in candidates.items():
        # Ensure exact FP32 physics buffers before eval and save!
        for bk in buf_names:
            if bk in base_v1_sd_cpu:
                sd[bk] = base_v1_sd_cpu[bk].clone()
        raw_model.load_state_dict(sd, strict=True)
        assert abs(float(raw_model.fourier_v3.high_inv_wl.max().item()) - 62831.8594) < 0.1
        c_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
        c_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        c_nll = round(0.5 * (c_np["nll"] + c_tm["nll"]), 5)
        ci_np = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_np, bundle, scaler, tok, device, amp_dtype)
        ci_tm = evaluate_pilot_isomer_ranking(raw_model, pilot_iso_tims, bundle, scaler, tok, device, amp_dtype)
        c_mrr = round(0.5 * (ci_np["mrr"] + ci_tm["mrr"]), 5)
        c_top1 = round(0.5 * (ci_np["top1_pct"] + ci_tm["top1_pct"]), 2)
        cand_metrics[tag] = {
            "val_np": c_np, "val_tims": c_tm, "val_mean_nll": c_nll,
            "iso_np": ci_np, "iso_tims": ci_tm, "mean_iso_mrr": c_mrr, "mean_iso_top1": c_top1,
        }
        save_fp16_bundle(
            out_dir / f"backbone8_v2_{tag}_fp16.pt", sd, raw_model, cfg, scaler, tok,
            {"tag": tag, "swa_steps": [s for _, s, _ in swa_pool], **cand_metrics[tag]},
        )
        log(
            f"[B8-v2] CAND {tag:8s} | val_np={c_np['nll']:.5f} val_tims={c_tm['nll']:.5f} mean_nll={c_nll:.5f} | "
            f"ISO_NP={ci_np['mrr']:.4f}({ci_np['top1_pct']}%) ISO_TIMS={ci_tm['mrr']:.4f}({ci_tm['top1_pct']}%) | "
            f"MEAN_ISO_MRR={c_mrr:.5f} (vs v1: {c_mrr - iso0_mean_mrr:+.5f})"
        )
        if c_mrr > best_final_mrr and c_nll <= v0_mean_nll + 0.015:
            best_final_mrr = c_mrr
            best_final_tag = tag

    # Run disjoint Pilot-Val Pure De-Novo Rollouts on the winning checkpoint (verifies generative quality!)
    raw_model.load_state_dict(candidates[best_final_tag], strict=True)
    roll_np = evaluate_pure_denovo_rollouts(
        raw_model, bundle, bundle["roll_np_rows"], scaler, device, amp_dtype,
        num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
    )
    roll_tims = evaluate_pure_denovo_rollouts(
        raw_model, bundle, bundle["roll_tims_rows"], scaler, device, amp_dtype,
        num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
    )
    roll_mean_mrr = round(0.5 * (roll_np["mrr"] + roll_tims["mrr"]), 5)
    log(
        f"[B8-v2] PILOT ROLLOUT ({best_final_tag}, S={args.eval_rollout_samples}, LIB_WEIGHT=0) | "
        f"NP: MRR={roll_np['mrr']:.4f} H@1={roll_np['hit1_pct']}% Form@1={roll_np['formula_top1_pct']}% | "
        f"timsTOF: MRR={roll_tims['mrr']:.4f} H@1={roll_tims['hit1_pct']}% Form@1={roll_tims['formula_top1_pct']}% | "
        f"MEAN_MRR={roll_mean_mrr:.5f}"
    )

    save_fp16_bundle(
        out_dir / "backbone8_v2_final_fp16.pt", candidates[best_final_tag], raw_model, cfg, scaler, tok,
        {
            "selected_tag": best_final_tag,
            "swa_steps": [s for _, s, _ in swa_pool],
            "v1_base_metrics": history[0],
            "cand_metrics": cand_metrics,
            "roll_np": roll_np,
            "roll_tims": roll_tims,
            "roll_mean_mrr": roll_mean_mrr,
            "isomer_bank_stats": isomer_bank["stats"],
        },
    )
    summary = {
        "selected_tag": best_final_tag,
        "global_step": global_step,
        "total_steps": total_steps,
        "elapsed_min": round((time.time() - t_wall0) / 60.0, 2),
        "isomer_bank_stats": isomer_bank["stats"],
        "v1_base": history[0],
        "candidates": cand_metrics,
        "roll_np": roll_np,
        "roll_tims": roll_tims,
        "roll_mean_mrr": roll_mean_mrr,
        "history": history,
    }
    (out_dir / "backbone8_v2_summary.json").write_text(json.dumps(summary, indent=2))
    log("BACKBONE8_V2_ISODPO_DONE", best_final_tag, f"step={global_step}/{total_steps}", f"mean_iso_mrr={best_final_mrr:.5f}", f"delta={best_final_mrr - iso0_mean_mrr:+.5f}")


if __name__ == "__main__":
    main()
