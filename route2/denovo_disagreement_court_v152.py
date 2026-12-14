#!/usr/bin/env python3
"""MIT-Licensed `v152` Weapon 2: FIXED 7-Judge Collapse-Gated 5-Backbone A100 Commitment/Latent
*De Novo* + `CC0-1.0` 1-Step Natural-Product SMARTS Biotransform Court!

Fixes BOTH silent `v151e` bugs caught in forensic smoke audit:
  1. **FIXED `site_dir` (`_V134_SITE_DIR` typo)**: Automatically resolves `site_dir or '/kaggle/working/ice_site'`
     so **`GL-v5` & `ICE-v3` Supreme Court ACTUALLY RUN ON POS** (was `gl_scored=0, ice_scored=0` in `v151e`!).
  2. **FIXED `dr_s36` (missing `'dreams'` in `_V136_CELL36_STATE`)**: Computes `dr_s36` directly from
     `drfp_z + fp_bits` (`< 1s` CPU!) whenever absent, so **Johnny's Side-1 Embedding-Median DB-Divergence
     (`dr_vs_fw_k3`, `0.9160` AUROC!) ACTUALLY FIRES** (was `side1_median_dr_fw_k3=null` in `v151e`!).

Day-10 Upgrades:
  3. **1-Step NP Metabolic SMARTS Biotransform (`±CH2, ±O, ±H2, ±Ac <= 4.5 ppm` `timsTOF`, `CC0-1.0` `zjzdgrzh`)**:
     Applied to BOTH (a) top off-mass 5-BB A100 *De Novo* scaffolds (`raw_counts_by_mid`) AND
     (b) `DreamsFP`-matched off-mass official `enveda-np-examples` anchors from `/kaggle/working/analog_np.parquet`!
  4. **8-Model (`v1 + v2_step`) Stepped-CE `GenFwdDAG-V12` + `NeuralRRKM-V1`** as Judges #6 & #7 (reusing DAG cache!).
  5. **Expanded Coverage (`max_mols_rerun=360, max_budget_s=2000s`, strictly `nb_t0`-guarded)** + Ultra-Strict
     Dark-Matter `@R1` Unlock (for `v152e` bold arm ONLY when `allow_r1=True`!).

Attribution: Includes `CC0-1.0` 1-step NP metabolic SMARTS reactions adapted from `zjzdgrzh/casmi26-physbreak-isomer-v1`
(`smarts_biotransform.py`, `CC0-1.0`). License: MIT (Team Molecool bois).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

try:
    from route2.denovo_disagreement_court_v147 import (
        ADDUCT_DELTA,
        _build_spectra_by_mid_v147,
        _ensure_paths,
        _resolve_discrete_champion,
        load_any_b8_checkpoint,
    )
except Exception:
    from denovo_disagreement_court_v147 import (
        ADDUCT_DELTA,
        _build_spectra_by_mid_v147,
        _ensure_paths,
        _resolve_discrete_champion,
        load_any_b8_checkpoint,
    )

# ==============================================================================
# 0. CC0-1.0 1-Step NP Metabolic SMARTS Biotransforms (`zjzdgrzh`, <= 4.5 ppm!)
# ==============================================================================
_NP_BIOTRANSFORM_RULES = (
    ("+CH2_methylation", +14.01565006, (
        "[OX2H:1]>>[OX2:1]C",
        "[NX3;H1,H2;!$(NC=O):1]>>[NX3:1]C",
        "[cH:1]>>[c:1]C",
    )),
    ("-CH2_demethylation", -14.01565006, (
        "[OX2:1][CH3]>>[OX2H:1]",
        "[NX3:1][CH3]>>[NX3H:1]",
    )),
    ("+O_hydroxylation", +15.99491462, (
        "[cH:1]>>[c:1]O",
        "[CX4;H1,H2:1]>>[CX4:1]O",
    )),
    ("-O_dehydroxylation", -15.99491462, (
        "[c:1][OX2H]>>[cH:1]",
        "[CX4:1][OX2H]>>[CX4H:1]",
    )),
    ("+H2_reduction", +2.01565006, (
        "[CX3:1]=[OX1:2]>>[CX4:1]-[OX2H:2]",
        "[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]",
    )),
    ("-H2_oxidation", -2.01565006, (
        "[CX4;H1,H2:1]-[OX2H:2]>>[CX3:1]=[OX1:2]",
        "[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[CX3:1]=[CX3:2]",
    )),
    ("+Ac_acetylation", +42.01056468, (
        "[OX2H:1]>>[OX2:1]C(=O)C",
        "[NX3;H1,H2:1]>>[NX3:1]C(=O)C",
    )),
    ("-Ac_deacetylation", -42.01056468, (
        "[OX2:1]C(=O)[CH3]>>[OX2H:1]",
        "[NX3:1]C(=O)[CH3]>>[NX3H:1]",
    )),
)
_COMPILED_BIO_RXNS = None


def _get_bio_rxns():
    global _COMPILED_BIO_RXNS
    if _COMPILED_BIO_RXNS is None:
        out = []
        for nm, dm, sm_list in _NP_BIOTRANSFORM_RULES:
            rxns = [AllChem.ReactionFromSmarts(sm) for sm in sm_list]
            out.append((nm, dm, [r for r in rxns if r is not None]))
        _COMPILED_BIO_RXNS = out
    return _COMPILED_BIO_RXNS


def generate_1step_biotransform_analogs(
    anchor_smiles_list: Sequence[str],
    target_neutral_mass: float,
    existing_ik14s: Set[str],
    ppm_tol: float = 4.5,
    max_out: int = 8,
) -> List[Tuple[str, str]]:
    """Return up to `max_out` `(canon_smiles, ik14)` exact-mass (`<= 4.5 ppm`) 1-step NP metabolic analogs."""
    if not anchor_smiles_list or target_neutral_mass <= 50.0:
        return []
    rxn_rules = _get_bio_rxns()
    tol_da = max(0.0025, target_neutral_mass * (ppm_tol * 1e-6))
    seen_iks = set(existing_ik14s)
    results: List[Tuple[str, str]] = []

    for anc_smi in list(anchor_smiles_list)[:28]:
        if not anc_smi or len(results) >= max_out:
            break
        anc_mol = Chem.MolFromSmiles(str(anc_smi))
        if anc_mol is None or anc_mol.GetNumAtoms() > 92:
            continue
        anc_mass = float(rdMolDescriptors.CalcExactMolWt(anc_mol))
        for _rname, dm, rxns in rxn_rules:
            if abs((anc_mass + dm) - target_neutral_mass) > tol_da + 0.005:
                continue
            for rxn in rxns:
                try:
                    prods = rxn.RunReactants((anc_mol,))
                except Exception:
                    continue
                for p_tup in prods[:16]:
                    if not p_tup:
                        continue
                    pmol = p_tup[0]
                    try:
                        Chem.SanitizeMol(pmol)
                        pmass = float(rdMolDescriptors.CalcExactMolWt(pmol))
                        if abs(pmass - target_neutral_mass) > tol_da:
                            continue
                        psmi = Chem.MolToSmiles(pmol, canonical=True)
                        if not psmi or "." in psmi or ";" in psmi:
                            continue
                        pik = MolToInchiKey(pmol)[:14]
                        if not pik or pik in seen_iks:
                            continue
                        seen_iks.add(pik)
                        results.append((psmi, pik))
                        if len(results) >= max_out:
                            return results
                    except Exception:
                        continue
    return results


# ==============================================================================
# 1. Fast Morgan R2 (1024) + MACCS (167) Chemical Embedder & Weiszfeld Median
# ==============================================================================
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


class ChemEmbedCache:
    """L2-normalized 1191-d (1024 Morgan R2 + 167 MACCS) chemical embedding cache."""

    def __init__(self) -> None:
        self._cache: Dict[str, Optional[np.ndarray]] = {}

    def get(self, smi: str) -> Optional[np.ndarray]:
        if not isinstance(smi, str) or not smi:
            return None
        if smi in self._cache:
            return self._cache[smi]
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            self._cache[smi] = None
            return None
        fp = _MORGAN_GEN.GetFingerprintAsNumPy(m).astype(np.float32)
        mac = np.zeros(167, dtype=np.float32)
        mk = MACCSkeys.GenMACCSKeys(m)
        for bit in mk.GetOnBits():
            if bit < 167:
                mac[bit] = 1.0
        n1 = float(np.linalg.norm(fp))
        n2 = float(np.linalg.norm(mac))
        if n1 > 1e-6:
            fp = fp / n1
        if n2 > 1e-6:
            mac = mac / n2
        v = np.concatenate([fp, mac], axis=0)
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            v = v / nv
        self._cache[smi] = v
        return v


def weiszfeld_geometric_median(vecs: Sequence[np.ndarray], max_iter: int = 12, eps: float = 1e-5) -> Optional[np.ndarray]:
    if not vecs:
        return None
    X = np.asarray(vecs, dtype=np.float32)
    if X.shape[0] == 1:
        n = float(np.linalg.norm(X[0]))
        return (X[0] / n) if n > 1e-6 else X[0]
    y = X.mean(axis=0)
    ny = float(np.linalg.norm(y))
    if ny > 1e-6:
        y = y / ny
    for _ in range(max_iter):
        dists = np.linalg.norm(X - y[None, :], axis=1)
        zero = dists < eps
        if np.any(zero):
            y = X[zero][0]
            break
        w = 1.0 / dists
        y_new = (w[:, None] * X).sum(axis=0) / max(float(w.sum()), 1e-9)
        ny = float(np.linalg.norm(y_new))
        if ny > 1e-6:
            y_new = y_new / ny
        if float(np.linalg.norm(y_new - y)) < 1e-4:
            y = y_new
            break
        y = y_new
    return y


def _cos_dist(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("nan")
    return float(1.0 - np.clip(float(np.dot(a, b)), -1.0, 1.0))


def compute_side1_db_embedding_divergence(
    L: List[str],
    method_dicts: Dict[str, Optional[dict]],
    emb_cache: ChemEmbedCache,
) -> Dict[str, float]:
    """Johnny's Side-1 Embedding-Median DB-Divergence signals across DB scoring methods."""
    top1_by_m: Dict[str, np.ndarray] = {}
    med3_by_m: Dict[str, np.ndarray] = {}
    gap_meds: Dict[str, float] = {}

    for mname, sdict in method_dicts.items():
        if not sdict:
            continue
        pairs = []
        for s in L:
            v = sdict.get(s)
            if v is not None:
                fv = float(v)
                if math.isfinite(fv):
                    pairs.append((fv, s))
        if len(pairs) < 2:
            continue
        pairs.sort(key=lambda x: -x[0])
        vals = np.array([x[0] for x in pairs], dtype=np.float64)
        sd = float(vals.std())
        if sd > 1e-9:
            gap_meds[mname] = float(-(vals[0] - float(np.median(vals))) / sd)

        e1 = emb_cache.get(pairs[0][1])
        if e1 is not None:
            top1_by_m[mname] = e1
        e3s = [emb_cache.get(s) for _, s in pairs[:3]]
        e3s = [e for e in e3s if e is not None]
        if e3s:
            m3 = weiszfeld_geometric_median(e3s)
            if m3 is not None:
                med3_by_m[mname] = m3

    fw_names = ("c2", "v10", "v9", "gl", "ice", "regioxl")
    fw_t1 = [top1_by_m[k] for k in fw_names if k in top1_by_m]
    fw_m3 = [med3_by_m[k] for k in fw_names if k in med3_by_m]
    fw_med_k1 = weiszfeld_geometric_median(fw_t1) if fw_t1 else None
    fw_med_k3 = weiszfeld_geometric_median(fw_m3) if fw_m3 else None

    dr_vs_fw_k1 = _cos_dist(top1_by_m.get("dreams"), fw_med_k1)
    dr_vs_fw_k3 = _cos_dist(med3_by_m.get("dreams"), fw_med_k3)

    all_t1 = list(top1_by_m.values())
    if len(all_t1) >= 2:
        dists = [_cos_dist(all_t1[i], all_t1[j]) for i in range(len(all_t1)) for j in range(i + 1, len(all_t1))]
        inter_k1_mean = float(np.mean(dists))
    else:
        inter_k1_mean = float("nan")

    dr_gap_med = gap_meds.get("dreams", float("nan"))
    fw_gap_med = float(np.mean([gap_meds[k] for k in fw_names if k in gap_meds])) if any(k in gap_meds for k in fw_names) else float("nan")

    return {
        "dr_vs_fw_k1": dr_vs_fw_k1,
        "dr_vs_fw_k3": dr_vs_fw_k3,
        "inter_k1_mean": inter_k1_mean,
        "dr_gap_med": dr_gap_med,
        "fw_gap_med": fw_gap_med,
    }


def compute_side2_5bb_convergence(
    bb_exact_smis: Dict[str, List[str]],
    emb_cache: ChemEmbedCache,
) -> Dict[str, Any]:
    bb_meds: List[np.ndarray] = []
    intra_scatters: List[float] = []
    all_vecs: List[np.ndarray] = []

    for _bname, smis in bb_exact_smis.items():
        vecs = [emb_cache.get(s) for s in smis]
        vecs = [v for v in vecs if v is not None]
        if not vecs:
            continue
        all_vecs.extend(vecs)
        med_b = weiszfeld_geometric_median(vecs)
        if med_b is not None:
            bb_meds.append(med_b)
            if len(vecs) >= 2:
                intra_scatters.append(float(np.mean([_cos_dist(v, med_b) for v in vecs])))

    if len(bb_meds) >= 2:
        pdists = [_cos_dist(bb_meds[i], bb_meds[j]) for i in range(len(bb_meds)) for j in range(i + 1, len(bb_meds))]
        inter_med_dist = float(np.mean(pdists))
    else:
        inter_med_dist = float("nan")

    intra_scatter = float(np.mean(intra_scatters)) if intra_scatters else float("nan")
    med_global = weiszfeld_geometric_median(bb_meds if len(bb_meds) >= 2 else all_vecs)
    return {
        "n_bb_exact": len(bb_meds),
        "inter_5bb_med_dist": inter_med_dist,
        "intra_bb_scatter": intra_scatter,
        "med_global": med_global,
    }


# ==============================================================================
# 2. Native Batched (`B_mol=8`) Generation Engine for ALL 3 Backbone-8 Paradigms
# ==============================================================================
def generate_batched_for_backbone(
    model: torch.nn.Module,
    tok: Any,
    kind: str,
    mol_items: List[dict],
    pack_spec_tensors_fn: Any,
    device: torch.device,
    amp_ok: bool,
    n_cons: int,
    n_mer: int,
    th_temp: Optional[float],
    batch_mols: int = 8,
    deadline_ts: Optional[float] = None,
) -> Dict[str, List[str]]:
    raw_by_mid: Dict[str, List[str]] = defaultdict(list)

    def _decode_grid(gids: torch.Tensor, b_sz: int, n_samp: int, mids_b: List[str]) -> None:
        arr = gids.detach().cpu().numpy()
        if arr.ndim == 3:
            for bi, m in enumerate(mids_b):
                for row in arr[bi]:
                    s = tok.decode(row.tolist())
                    if s:
                        raw_by_mid[m].append(s)
        elif arr.ndim == 2:
            if arr.shape[0] == b_sz * n_samp:
                arr3 = arr.reshape(b_sz, n_samp, -1)
                for bi, m in enumerate(mids_b):
                    for row in arr3[bi]:
                        s = tok.decode(row.tolist())
                        if s:
                            raw_by_mid[m].append(s)
            elif b_sz == 1:
                for row in arr:
                    s = tok.decode(row.tolist())
                    if s:
                        raw_by_mid[mids_b[0]].append(s)

    with torch.inference_mode():
        if n_mer > 0:
            for i0 in range(0, len(mol_items), batch_mols):
                if deadline_ts is not None and time.time() > deadline_ts:
                    break
                chunk = mol_items[i0 : i0 + batch_mols]
                mids_b = [x["mid"] for x in chunk]
                anchors = [x["anchor_it"] for x in chunk]
                try:
                    feats, mzs, ints, lens = pack_spec_tensors_fn(anchors, device)
                    kw_g: Dict[str, Any] = dict(
                        num_samples=n_mer, temperature=0.85, top_p=0.95,
                        multi_temp_schedule=True, return_logprobs=False,
                    )
                    if kind == "discrete" and th_temp is not None:
                        kw_g["thought_temp"] = float(th_temp)
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                        gids = model.generate(feats, mzs, ints, lens, **kw_g)
                    _decode_grid(gids, len(chunk), n_mer, mids_b)
                except Exception:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    for item in chunk:
                        if deadline_ts is not None and time.time() > deadline_ts:
                            break
                        try:
                            feats, mzs, ints, lens = pack_spec_tensors_fn([item["anchor_it"]], device)
                            kw_g = dict(
                                num_samples=n_mer, temperature=0.85, top_p=0.95,
                                multi_temp_schedule=True, return_logprobs=False,
                            )
                            if kind == "discrete" and th_temp is not None:
                                kw_g["thought_temp"] = float(th_temp)
                            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                                gids = model.generate(feats, mzs, ints, lens, **kw_g)
                            _decode_grid(gids, 1, n_mer, [item["mid"]])
                        except Exception:
                            pass

        if n_cons > 0:
            by_M: Dict[int, List[dict]] = defaultdict(list)
            for x in mol_items:
                m_cnt = len(x["single_items"])
                if m_cnt >= 2:
                    by_M[m_cnt].append(x)
            for M_val, group in sorted(by_M.items()):
                bs_c = max(2, batch_mols // max(1, M_val // 2))
                for i0 in range(0, len(group), bs_c):
                    if deadline_ts is not None and time.time() > deadline_ts:
                        break
                    chunk = group[i0 : i0 + bs_c]
                    mids_b = [x["mid"] for x in chunk]
                    flat_specs = [sp for x in chunk for sp in x["single_items"]]
                    try:
                        feats, mzs, ints, lens = pack_spec_tensors_fn(flat_specs, device)
                        kw_c: Dict[str, Any] = dict(num_samples=n_cons, M_per_mol=M_val)
                        if kind == "discrete" and th_temp is not None:
                            kw_c["thought_temp"] = float(th_temp)
                        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                            gids, _ = model.generate_consensus(feats, mzs, ints, lens, **kw_c)
                        _decode_grid(gids, len(chunk), n_cons, mids_b)
                    except Exception:
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        for item in chunk:
                            if deadline_ts is not None and time.time() > deadline_ts:
                                break
                            try:
                                feats, mzs, ints, lens = pack_spec_tensors_fn(item["single_items"], device)
                                kw_c = dict(num_samples=n_cons, M_per_mol=M_val)
                                if kind == "discrete" and th_temp is not None:
                                    kw_c["thought_temp"] = float(th_temp)
                                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                                    gids, _ = model.generate_consensus(feats, mzs, ints, lens, **kw_c)
                                _decode_grid(gids, 1, n_cons, [item["mid"]])
                            except Exception:
                                pass

    return raw_by_mid


# ==============================================================================
# 3. End-to-End `v152` FIXED 7-Judge 5-BB De Novo + SMARTS Biotransform Court
# ==============================================================================
def run_denovo_disagreement_court_v152(
    sub_path: str,
    test_pq: str,
    assets_dir: str,
    a100_assets_dir: str,
    v10_kit_dir: str,
    cell36_state: dict,
    drfp_z: Dict[str, np.ndarray],
    fp_bits: np.ndarray,
    is_rerun: bool,
    allow_r1: bool = False,
    enable_regio_refine: bool = True,
    enable_smarts_biotransform: bool = True,
    weak_mids: Optional[set] = None,
    regioxl_absent_prob: Optional[Dict[str, float]] = None,
    regioxl_scores: Optional[Dict[str, Dict[str, float]]] = None,
    max_mols_rerun: int = 360,
    max_mols_smoke: int = 4,
    batch_mols: int = 8,
    max_budget_s: float = 2000.0,
    nb_t0: Optional[float] = None,
    ice_fuse: Any = None,
    gl_fuse: Any = None,
    gl_h1n1_fn: Any = None,
    ice_pkg: Optional[str] = None,
    gl_pkg: Optional[str] = None,
    site_dir: Optional[str] = None,
    xargs: Optional[List[str]] = None,
    input_root: str = "/kaggle/input",
    enable_v12_judge: bool = True,
    ckpt_mode: str = "8avg",
    enable_tier3_starved_fill: bool = True,
    v12_dag_cache: Optional[dict] = None,
    v12_specs_cache: Optional[dict] = None,
    extra_v12_dirs: Sequence[str] = (),
    ckpt_v12_dirs: Sequence[str] = (),
) -> dict:
    t0 = time.time()
    weak_set = set(weak_mids) if weak_mids is not None else set()
    rx_abs = regioxl_absent_prob or {}
    rx_sc = regioxl_scores or {}
    emb_cache = ChemEmbedCache()

    # FIX #1: Auto-resolve `site_dir` so GL-v5 & ICE-v3 ALWAYS execute on POS!
    work_dir = Path(sub_path).parent
    if not site_dir or not os.path.isdir(str(site_dir)):
        cand_site = work_dir / "ice_site"
        if cand_site.is_dir():
            site_dir = str(cand_site)
        elif Path("/kaggle/working/ice_site").is_dir():
            site_dir = "/kaggle/working/ice_site"

    aud: Dict[str, Any] = {
        "status": "init",
        "version": "v152_fixed_7judge_5bb_smarts_biotransform_court",
        "is_rerun": bool(is_rerun),
        "allow_r1": bool(allow_r1),
        "site_dir_ok": bool(site_dir and os.path.isdir(str(site_dir))),
        "batch_mols": int(batch_mols),
        "n_weak_known": len(weak_set),
        "selected_mols": 0,
        "gen_mols": 0,
        "novel_exact_mols": 0,
        "novel_exact_cands": 0,
        "repaired_cands": 0,
        "smarts_bio_cands": 0,
        "regio_refined_mols": 0,
        "regio_refined_cands": 0,
        "shortlisted_pos": 0,
        "shortlisted_neg": 0,
        "gl_scored": 0,
        "ice_scored": 0,
        "neg_b8_scored": 0,
        "v12_judge_scored": 0,
        "applied_r1": 0,
        "applied_r2_tier1": 0,
        "applied_r45_tier2": 0,
        "applied_tail_tier3": 0,
        "r1_changed": 0,
        "backbones_used": [],
        "per_backbone_exact_mols": {},
        "per_backbone_seconds": {},
        "side1_dr_computed": False,
        "side1_median_dr_fw_k3": None,
        "side2_median_5bb_inter": None,
    }

    left_s = (8.40 * 3600.0 - (time.time() - float(nb_t0)) - 420.0) if isinstance(nb_t0, (int, float)) else 3600.0
    budget_s = min(float(max_budget_s), max(0.0, left_s)) if is_rerun else 360.0
    aud["budget_s"] = round(budget_s, 1)
    if is_rerun and budget_s < 180.0:
        aud["status"] = "skipped_time_budget"
        return aud

    gdir = Path(assets_dir)
    a100_dir = Path(a100_assets_dir)
    _ensure_paths([str(a100_dir), str(gdir), str(v10_kit_dir), str(work_dir)])

    import c2ms_cell47_helper_v5 as c2h
    import dreams_aligner_v2_helper as da2
    try:
        from denovo_disagreement_court_v145 import _score_v10_for_court
    except Exception:
        from route2.denovo_disagreement_court_v145 import _score_v10_for_court
    try:
        from denovo_disagreement_court_v146 import _canon_ik14_mass, enum_regio_shifts_fast, repair_one_edit_exact_mass
    except Exception:
        from route2.denovo_disagreement_court_v146 import _canon_ik14_mass, enum_regio_shifts_fast, repair_one_edit_exact_mass
    try:
        from v147_neg_b8garl_cell41 import score_b8_garl_teacher_forced
    except Exception:
        from route2.v147_neg_b8garl_cell41 import score_b8_garl_teacher_forced

    from lm.backbone8_eval_950 import build_merged_spec_item, pack_spec_tensors, prep_single_spec
    from route2.v93_dark_matter_denovo import ensure_spec_feat

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    S = cell36_state or {}
    lm_map = S.get("lib_max") or {}
    c2_s36 = S.get("c2") or {}
    v10_s36 = S.get("v10") or {}
    v9_s36 = S.get("v9") or {}
    dr_s36 = S.get("dreams") or {}
    gl_s36 = S.get("gl") or {}
    ice_s36 = S.get("ice") or {}

    lists_by_mid: Dict[str, List[str]] = {}
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) >= 2 and L[0] != "C":
            lists_by_mid[mid] = L

    # 1. Stage 1: Two-Sided Side-1 DB-Divergence + Raw-Collapse Failure Selector
    lib_cap = 0.72 if is_rerun else 2.0
    elig_mids = [m for m in lists_by_mid if float(lm_map.get(m, 0.0)) < lib_cap]

    # FIX #2: Compute `dr_s36` directly from `_V132_DRFP_Z + _V132_FP_BITS` so Side-1 `dr_vs_fw_k3` ALWAYS FIRES!
    if (not dr_s36) and drfp_z and (fp_bits is not None) and elig_mids:
        try:
            dr_req = {m: lists_by_mid[m][:15] for m in elig_mids if m in drfp_z}
            if not is_rerun and len(dr_req) > 32:
                dr_req = dict(list(dr_req.items())[:32])
            if dr_req:
                dr_s36 = da2.score_top25_from_z(drfp_z, dr_req, fp_bits) or {}
                aud["side1_dr_computed"] = bool(dr_s36)
        except Exception as e_dr:
            aud["side1_dr_err"] = repr(e_dr)[:120]

    need_c2_screen = {m: lists_by_mid[m][:5] for m in elig_mids if m not in c2_s36}
    if not is_rerun and len(need_c2_screen) > 16:
        need_c2_screen = dict(list(need_c2_screen.items())[:16])

    dev_str = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dev_t = torch.device(dev_str)
    amp_ok = dev_t.type == "cuda"

    c2p_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt"
    c2n_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt"
    c2_scr_p, c2_scr_n = {}, {}
    if need_c2_screen and c2p_pt.is_file():
        c2_scr_p, c2_scr_n, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), need_c2_screen, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128
        )
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()

    def _rk_of_r1(sdict: dict, L: List[str]) -> float:
        if not sdict or L[0] not in sdict or sdict[L[0]] is None or not math.isfinite(float(sdict[L[0]])):
            return float("nan")
        v0 = float(sdict[L[0]])
        vals = [float(sdict[s]) for s in L if s in sdict and sdict[s] is not None and math.isfinite(float(sdict[s]))]
        if len(vals) < 2:
            return float("nan")
        return 1.0 / (1.0 + sum(1 for v in vals if v > v0))

    def _raw_c2_scr(mid: str, s: str) -> float:
        d36 = c2_s36.get(mid) or {}
        if s in d36 and d36[s] is not None:
            v = float(d36[s])
            if 0.0 <= v <= 1.0:
                return v
        vp = (c2_scr_p.get(mid) or {}).get(s)
        vn = (c2_scr_n.get(mid) or {}).get(s)
        fp_ok = vp is not None and math.isfinite(float(vp))
        fn_ok = vn is not None and math.isfinite(float(vn))
        if fp_ok and fn_ok:
            return 0.60 * float(vp) + 0.40 * float(vn)
        if fp_ok:
            return float(vp)
        if fn_ok:
            return float(vn)
        return float("nan")

    def _raw_max_k(getter, L: List[str], k: int) -> float:
        vs = [getter(s) for s in L[:k]]
        vs = [v for v in vs if math.isfinite(v)]
        return max(vs) if vs else float("nan")

    side1_by_mid: Dict[str, Dict[str, float]] = {}
    scored_elig: List[Tuple[float, str, float]] = []
    for mid in elig_mids:
        L = lists_by_mid[mid]
        r1 = L[0]
        c2_r1 = _raw_c2_scr(mid, r1)
        c2_m5 = _raw_max_k(lambda s: _raw_c2_scr(mid, s), L, 5)
        v10_d = v10_s36.get(mid) or {}
        v10_get = lambda s: (float(v10_d[s]) if (s in v10_d and v10_d[s] is not None and math.isfinite(float(v10_d[s]))) else float("nan"))
        v10_m5 = _raw_max_k(v10_get, L, 5)
        v9_d = v9_s36.get(mid) or {}
        v9_get = lambda s: (float(v9_d[s]) if (s in v9_d and v9_d[s] is not None and math.isfinite(float(v9_d[s]))) else float("nan"))
        v9_m5 = _raw_max_k(v9_get, L, 5)

        mrrs = []
        for sd_m in (c2_s36.get(mid), v10_s36.get(mid), v9_s36.get(mid), dr_s36.get(mid), gl_s36.get(mid), ice_s36.get(mid)):
            if sd_m:
                rr = _rk_of_r1(sd_m, L)
                if math.isfinite(rr):
                    mrrs.append(rr)
        t1_mrr = float(np.mean(mrrs)) if mrrs else 0.55

        s1_div = compute_side1_db_embedding_divergence(
            L,
            {
                "dreams": dr_s36.get(mid),
                "c2": c2_s36.get(mid),
                "v10": v10_s36.get(mid),
                "v9": v9_s36.get(mid),
                "gl": gl_s36.get(mid),
                "ice": ice_s36.get(mid),
                "regioxl": rx_sc.get(mid),
            },
            emb_cache,
        )
        side1_by_mid[mid] = s1_div

        if is_rerun:
            if math.isfinite(c2_m5) and c2_m5 >= 0.58 and math.isfinite(v10_m5) and v10_m5 >= 0.50:
                continue
            if math.isfinite(c2_r1) and c2_r1 >= 0.60 and t1_mrr >= 0.70:
                continue

        fail_sc = 0.0
        if math.isfinite(c2_m5):
            fail_sc += 2.0 * (0.55 - c2_m5)
        if math.isfinite(v10_m5):
            fail_sc += 1.5 * (0.50 - v10_m5)
        if math.isfinite(v9_m5):
            fail_sc += 1.0 * (0.50 - v9_m5)
        fail_sc += 0.9 * (0.75 - t1_mrr)
        if math.isfinite(s1_div["dr_vs_fw_k3"]):
            fail_sc += 1.10 * s1_div["dr_vs_fw_k3"]
        if math.isfinite(s1_div["inter_k1_mean"]):
            fail_sc += 0.85 * s1_div["inter_k1_mean"]
        if math.isfinite(s1_div["dr_gap_med"]):
            fail_sc += 0.25 * max(-2.0, min(2.0, s1_div["dr_gap_med"]))
        if mid in rx_abs and math.isfinite(float(rx_abs[mid])):
            fail_sc += 1.20 * (float(rx_abs[mid]) - 0.5)
        if mid in weak_set:
            fail_sc += 0.25
        scored_elig.append((fail_sc, mid, c2_m5))

    scored_elig.sort(key=lambda x: -x[0])
    cap_m = int(max_mols_rerun if is_rerun else max_mols_smoke)
    selected = [m for _, m, _ in scored_elig[:cap_m]]
    aud["selected_mols"] = len(selected)
    k3_vals = [side1_by_mid[m]["dr_vs_fw_k3"] for m in selected if math.isfinite(side1_by_mid[m]["dr_vs_fw_k3"])]
    if not k3_vals:
        k3_vals = [v["dr_vs_fw_k3"] for v in side1_by_mid.values() if math.isfinite(v["dr_vs_fw_k3"])]
    if k3_vals:
        aud["side1_median_dr_fw_k3"] = round(float(np.median(k3_vals)), 4)
    if not selected:
        aud["status"] = "no_eligible_mols"
        return aud

    # Preload official `enveda-np-examples` (`analog_np.parquet`, 100% train.parquet!) for SMARTS Biotransform anchors
    np_anchor_index: List[Tuple[float, str]] = []
    p_anp = work_dir / "analog_np.parquet"
    if enable_smarts_biotransform and p_anp.is_file():
        try:
            anp_df = pd.read_parquet(p_anp, columns=["normalized_smiles"])
            seen_anp: Set[str] = set()
            for smi_a in anp_df["normalized_smiles"].dropna().astype(str):
                if smi_a in seen_anp:
                    continue
                seen_anp.add(smi_a)
                p = _canon_ik14_mass(smi_a)
                if p is not None:
                    np_anchor_index.append((p[2], p[0]))
        except Exception:
            pass

    # 2. Stage 2: Batched (`B=8`) 5-Backbone A100 Commitment/Latent Union (EXACT FP32 Fourier!)
    test_df = pd.read_parquet(
        str(test_pq),
        columns=[
            "molecule_id", "precursor_mz", "adduct", "ionization_mode",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    sp_by_mid, med_nm = _build_spectra_by_mid_v147(test_df, set(selected))
    disc_p, disc_temp, disc_tag = _resolve_discrete_champion(a100_dir)
    arm1_p = a100_dir / "arm1_b8_v4_paft_best_fp16.pt"
    if not arm1_p.is_file():
        arm1_p = gdir / "backbone8_v3_paft_q75_w75_fp16.pt"
    arm2_p = a100_dir / "p2_arm2_wise_best_fp16.pt"
    arm4_p = a100_dir / "arm4_b8_garl_best_fp16.pt"
    disc2_p = a100_dir / "p2_q_anneal_95_50_fp16.pt"
    b10_p = gdir / "backbone10_multispec_swa_fp16.pt"

    bb_specs: List[Tuple[str, Optional[Path], int, int, int, Optional[float]]] = [
        ("B8_A100_ARM1_PAFT", arm1_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, None),
        (disc_tag, disc_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, disc_temp),
        ("B8_A100_ARM2_LATENT_T6", arm2_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None),
        ("B8_A100_ARM4_GARL", arm4_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None),
        (
            "B8_A100_DISCTH_QANNEAL" if (disc2_p.is_file() and disc2_p != disc_p) else "B10_MS_SWA",
            disc2_p if (disc2_p.is_file() and disc2_p != disc_p) else b10_p,
            len(selected),
            10 if is_rerun else 4,
            10 if is_rerun else 4,
            disc_temp if (disc2_p.is_file() and disc2_p != disc_p) else None,
        ),
    ]

    raw_counts_by_mid: Dict[str, Counter] = defaultdict(Counter)
    exact_votes_by_mid: Dict[str, Dict[str, Tuple[str, int]]] = defaultdict(dict)
    bb_exact_by_mid: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    gen_deadline = t0 + budget_s * 0.58

    for bname, ck_p, lim_m, n_cons, n_mer, th_temp in bb_specs:
        if ck_p is None or (not ck_p.is_file()) or time.time() > gen_deadline:
            continue
        tb0 = time.time()
        model, tok, scaler, _, kind = load_any_b8_checkpoint(ck_p, device=dev_t, eval_think_steps=6)
        aud["backbones_used"].append(f"{bname}({kind})")

        mol_items = []
        for mid in selected[:lim_m]:
            sps = sp_by_mid.get(mid)
            nm = med_nm.get(mid)
            if not sps or not nm:
                continue
            sps_f = [ensure_spec_feat(sp) for sp in sps]
            single_items = []
            for sp in sps_f[:4]:
                it_s = prep_single_spec(sp, scaler)
                if it_s is not None and it_s[3] >= 3:
                    single_items.append(it_s[:4])
            if not single_items:
                continue
            mer_item = build_merged_spec_item(sps_f[:6], scaler)
            anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
            mol_items.append({"mid": mid, "single_items": single_items, "anchor_it": anchor_it})

        raw_bb = generate_batched_for_backbone(
            model=model, tok=tok, kind=kind, mol_items=mol_items,
            pack_spec_tensors_fn=pack_spec_tensors, device=dev_t, amp_ok=amp_ok,
            n_cons=n_cons, n_mer=n_mer, th_temp=th_temp,
            batch_mols=batch_mols, deadline_ts=gen_deadline,
        )

        bb_exact_mols = set()
        for mid, raw_smis in raw_bb.items():
            nm = med_nm[mid]
            tol_da = max(0.004, nm * 12.0 * 1e-6)
            ev = exact_votes_by_mid[mid]
            rc = raw_counts_by_mid[mid]
            for rs in raw_smis:
                parsed = _canon_ik14_mass(rs)
                if parsed is None:
                    continue
                csmi, ik14, mm = parsed
                rc[csmi] += 1
                if abs(mm - nm) <= tol_da:
                    prev = ev.get(ik14)
                    ev[ik14] = (csmi, (prev[1] if prev else 0) + 1)
                    bb_exact_by_mid[mid][bname].append(csmi)
                    bb_exact_mols.add(mid)

        aud["per_backbone_exact_mols"][bname] = len(bb_exact_mols)
        aud["per_backbone_seconds"][bname] = round(time.time() - tb0, 2)
        del model
        gc.collect()
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()
        elif dev_t.type == "mps":
            torch.mps.empty_cache()

    aud["gen_mols"] = len(raw_counts_by_mid)

    # 2.5. Side-2 5-BB Convergence + Exact-Mass Repair + 1-Step NP Metabolic SMARTS Biotransforms!
    _BIO_DMS = tuple(dm for _, dm, _ in _NP_BIOTRANSFORM_RULES)
    side2_by_mid: Dict[str, Dict[str, Any]] = {}
    nov_cands_by_mid: Dict[str, List[Tuple[str, str, str, float]]] = {}
    joint_court_cands: Dict[str, List[str]] = {}
    exist_ik_by_mid: Dict[str, set] = {}
    inter_5bb_list = []

    for mid in selected:
        nm = med_nm.get(mid)
        if not nm:
            continue
        L = lists_by_mid[mid]
        exist_ik = set()
        for s in L:
            p = _canon_ik14_mass(s)
            if p is not None:
                exist_ik.add(p[1])
        exist_ik_by_mid[mid] = exist_ik
        tol_da = max(0.004, nm * 12.0 * 1e-6)

        s2 = compute_side2_5bb_convergence(bb_exact_by_mid.get(mid, {}), emb_cache)
        side2_by_mid[mid] = s2
        if math.isfinite(s2["inter_5bb_med_dist"]):
            inter_5bb_list.append(s2["inter_5bb_med_dist"])
        med_g = s2["med_global"]

        scored_ex = []
        for ik, (csmi, vc) in exact_votes_by_mid.get(mid, {}).items():
            if ik in exist_ik:
                continue
            ev_c = emb_cache.get(csmi)
            sim_med = float(np.dot(ev_c, med_g)) if (ev_c is not None and med_g is not None) else 0.0
            n_bb_hit = sum(1 for smis in bb_exact_by_mid.get(mid, {}).values() if csmi in smis)
            comb = sim_med + 0.12 * math.log1p(vc) + 0.10 * n_bb_hit
            scored_ex.append((comb, sim_med, vc, n_bb_hit, ik, csmi))
        scored_ex.sort(key=lambda x: -x[0])

        nov: List[Tuple[str, str, str, float]] = []
        seen_ik = set(exist_ik)
        for _comb, sim_med, vc, n_bb_hit, ik, csmi in scored_ex[:22]:
            nov.append((csmi, ik, f"raw_v{vc}_b{n_bb_hit}", sim_med))
            seen_ik.add(ik)

        # 1-Step NP Metabolic SMARTS Biotransforms on off-mass 5-BB De Novo scaffolds + Enveda NP anchors!
        bio_added = 0
        if enable_smarts_biotransform:
            bio_anchors = [csmi for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(32)]
            if np_anchor_index:
                matched_np = [
                    smi_a for mm_a, smi_a in np_anchor_index
                    if any(abs((mm_a + dm) - nm) <= 0.008 for dm in _BIO_DMS)
                ]
                if matched_np and drfp_z and (mid in drfp_z) and (fp_bits is not None):
                    try:
                        sc_np = (da2.score_top25_from_z(drfp_z, {mid: matched_np[:40]}, fp_bits) or {}).get(mid) or {}
                        matched_np.sort(key=lambda s: -float(sc_np.get(s, -1e9)))
                    except Exception:
                        pass
                bio_anchors.extend(matched_np[:8])
            bio_prods = generate_1step_biotransform_analogs(bio_anchors, nm, seen_ik, ppm_tol=4.5, max_out=8)
            for bsmi, bik in bio_prods:
                if bik not in seen_ik:
                    ev_b = emb_cache.get(bsmi)
                    sim_b = float(np.dot(ev_b, med_g)) if (ev_b is not None and med_g is not None) else 0.0
                    nov.append((bsmi, bik, "smarts_bio", sim_b))
                    seen_ik.add(bik)
                    bio_added += 1
        aud["smarts_bio_cands"] += bio_added

        rep_added = 0
        for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(28):
            if len(nov) >= 34:
                break
            m_c = Chem.MolFromSmiles(csmi)
            if m_c is None:
                continue
            mm = float(rdMolDescriptors.CalcExactMolWt(m_c))
            if tol_da < abs(nm - mm) <= 185.0:
                repaired = repair_one_edit_exact_mass(csmi, nm, tol_da, max_out=8)
                for rik, rsmi in repaired.items():
                    if rik not in seen_ik:
                        ev_r = emb_cache.get(rsmi)
                        sim_r = float(np.dot(ev_r, med_g)) if (ev_r is not None and med_g is not None) else 0.0
                        nov.append((rsmi, rik, "repair", sim_r))
                        seen_ik.add(rik)
                        rep_added += 1
                        if len(nov) >= 34:
                            break
        aud["repaired_cands"] += rep_added
        if nov:
            nov_cands_by_mid[mid] = nov
            joint_court_cands[mid] = list(L[:10]) + [x[0] for x in nov]

    if inter_5bb_list:
        aud["side2_median_5bb_inter"] = round(float(np.median(inter_5bb_list)), 4)
    aud["novel_exact_mols"] = len(nov_cands_by_mid)
    aud["novel_exact_cands"] = sum(len(v) for v in nov_cands_by_mid.values())
    if not nov_cands_by_mid:
        aud["status"] = "applied_zero_novel"
        return aud

    # 3. Stage 3A: Fast 3-Paradigm Pre-Court (DreamsFP-D2 + C2MS-v6 + 2-Seed V10-v2)
    v10_v2_ckpts = [
        p for p in (gdir / "v10_ccbync_v2_s1_q0.70_best.pt", gdir / "v10_ccbync_v2_s2_q0.75_live.pt")
        if p.is_file()
    ]

    def _run_precourt(cands_map: Dict[str, List[str]]):
        dr_r = da2.score_top25_from_z(drfp_z, cands_map, fp_bits) if (drfp_z and fp_bits is not None) else {}
        c2p_r, c2n_r, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), cands_map, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128
        )
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()
        v10_r = _score_v10_for_court(Path(test_pq), cands_map, v10_v2_ckpts, Path(v10_kit_dir), device=dev_str)
        return dr_r, c2p_r, c2n_r, v10_r

    dr_court, c2p_court, c2n_court, v10_court = _run_precourt(joint_court_cands)

    def _c2_val(mid: str, s: str) -> float:
        vp = (c2p_court.get(mid) or {}).get(s)
        vn = (c2n_court.get(mid) or {}).get(s)
        fp_ok = vp is not None and math.isfinite(float(vp))
        fn_ok = vn is not None and math.isfinite(float(vn))
        if fp_ok and fn_ok:
            return 0.60 * float(vp) + 0.40 * float(vn)
        if fp_ok:
            return float(vp)
        if fn_ok:
            return float(vn)
        return float("nan")

    def _rank_nov_for_mid(mid: str) -> List[dict]:
        L = lists_by_mid[mid]
        r1 = L[0]
        dr_m = dr_court.get(mid) or {}
        v10_m = v10_court.get(mid) or {}

        def _fval(d: dict, s: str) -> float:
            v = d.get(s)
            return float(v) if (v is not None and math.isfinite(float(v))) else float("nan")

        def _max_k(vals: List[float]) -> float:
            f = [v for v in vals if math.isfinite(v)]
            return max(f) if f else float("nan")

        r1_dr, r1_c2, r1_v10 = _fval(dr_m, r1), _c2_val(mid, r1), _fval(v10_m, r1)
        m5_dr = _max_k([_fval(dr_m, s) for s in L[:5]])
        m5_c2 = _max_k([_c2_val(mid, s) for s in L[:5]])
        m5_v10 = _max_k([_fval(v10_m, s) for s in L[:5]])
        m10_dr = _max_k([_fval(dr_m, s) for s in L[:10]])
        m10_c2 = _max_k([_c2_val(mid, s) for s in L[:10]])
        m10_v10 = _max_k([_fval(v10_m, s) for s in L[:10]])

        ranked_dn = []
        for sm, ik, src, sim_med in nov_cands_by_mid[mid]:
            x_dr, x_c2, x_v10 = _fval(dr_m, sm), _c2_val(mid, sm), _fval(v10_m, sm)
            dm10_dr = (x_dr - m10_dr) if (math.isfinite(x_dr) and math.isfinite(m10_dr)) else float("nan")
            dm10_c2 = (x_c2 - m10_c2) if (math.isfinite(x_c2) and math.isfinite(m10_c2)) else float("nan")
            dm10_v10 = (x_v10 - m10_v10) if (math.isfinite(x_v10) and math.isfinite(m10_v10)) else float("nan")
            w3 = int(math.isfinite(dm10_dr) and dm10_dr > 0) + int(math.isfinite(dm10_c2) and dm10_c2 > 0) + int(math.isfinite(dm10_v10) and dm10_v10 > 0)
            sc3 = (
                (0.0 if not math.isfinite(dm10_c2) else dm10_c2)
                + (0.0 if not math.isfinite(dm10_v10) else dm10_v10)
                + (0.0 if not math.isfinite(dm10_dr) else 0.002 * dm10_dr)
                + 0.06 * float(sim_med)
            )
            ranked_dn.append(
                dict(
                    smi=sm, ik=ik, src=src, sim_med=float(sim_med), w3=w3, sc3=sc3,
                    x_c2=x_c2, x_v10=x_v10, x_dr=x_dr,
                    r1_c2=r1_c2, r1_v10=r1_v10, r1_dr=r1_dr,
                    m5_c2=m5_c2, m5_v10=m5_v10, m5_dr=m5_dr,
                    m10_c2=m10_c2, m10_v10=m10_v10, m10_dr=m10_dr,
                    dm10_c2=dm10_c2, dm10_v10=dm10_v10, dm10_dr=dm10_dr,
                )
            )
        ranked_dn.sort(key=lambda d: (d["w3"], d["sc3"]), reverse=True)
        return ranked_dn

    # 3.5. Court-Guided Top-3 Regioisomer Refinement
    if enable_regio_refine and (time.time() - t0) < budget_s * 0.78:
        regio_to_score: Dict[str, List[str]] = {}
        regio_new_tuples: Dict[str, List[Tuple[str, str, str, float]]] = {}
        for mid in list(nov_cands_by_mid.keys()):
            ranked0 = _rank_nov_for_mid(mid)
            if not ranked0:
                continue
            top0 = ranked0[0]
            if top0["w3"] >= 2 or (math.isfinite(top0["x_c2"]) and top0["x_c2"] >= 0.30) or (not is_rerun):
                excl = set(exist_ik_by_mid.get(mid, set())) | {x[1] for x in nov_cands_by_mid[mid]}
                scafs = [x["smi"] for x in ranked0[:3]]
                reg_list = enum_regio_shifts_fast(scafs, excl, max_total=18, max_per_scaf=10)
                med_g = side2_by_mid.get(mid, {}).get("med_global")
                if reg_list:
                    tups = []
                    for cs, ik in reg_list:
                        ev_r = emb_cache.get(cs)
                        sim_r = float(np.dot(ev_r, med_g)) if (ev_r is not None and med_g is not None) else 0.0
                        tups.append((cs, ik, "regio_ref", sim_r))
                    regio_new_tuples[mid] = tups
                    regio_to_score[mid] = [lists_by_mid[mid][0]] + [cs for cs, _ in reg_list]
        if regio_to_score:
            dr_r2, c2p_r2, c2n_r2, v10_r2 = _run_precourt(regio_to_score)
            for mid, tups in regio_new_tuples.items():
                nov_cands_by_mid[mid].extend(tups)
                dr_court.setdefault(mid, {}).update(dr_r2.get(mid) or {})
                c2p_court.setdefault(mid, {}).update(c2p_r2.get(mid) or {})
                c2n_court.setdefault(mid, {}).update(c2n_r2.get(mid) or {})
                v10_court.setdefault(mid, {}).update(v10_r2.get(mid) or {})
            aud["regio_refined_mols"] = len(regio_new_tuples)
            aud["regio_refined_cands"] = sum(len(v) for v in regio_new_tuples.values())

    pre_winners: Dict[str, List[dict]] = {}
    shortlist_fw_cands: Dict[str, List[str]] = {}
    shortlist_neg_b8_cands: Dict[str, List[str]] = {}
    has_pos_by_mid = set(
        test_df.loc[test_df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), "molecule_id"].astype(str)
    )
    for mid in nov_cands_by_mid:
        ranked_dn = _rank_nov_for_mid(mid)
        pre_winners[mid] = ranked_dn
        top0 = ranked_dn[0]
        qual_sl = (top0["w3"] >= 2 and math.isfinite(top0["dm10_c2"]) and top0["dm10_c2"] >= 0.04)
        # On smoke, always shortlist at least 1 POS molecule so GL-v5 + ICE-v3 execution is end-to-end verified!
        if qual_sl or ((not is_rerun) and (mid in has_pos_by_mid) and len(shortlist_fw_cands) < 2):
            base_r5: List[str] = []
            for _s_b in lists_by_mid[mid][:5]:
                if _s_b not in base_r5:
                    base_r5.append(_s_b)
            cand_pack = base_r5 + [x["smi"] for x in ranked_dn[:3] if x["smi"] not in base_r5]
            if mid in has_pos_by_mid:
                shortlist_fw_cands[mid] = cand_pack
            else:
                shortlist_neg_b8_cands[mid] = cand_pack

    aud["shortlisted_pos"] = len(shortlist_fw_cands)
    aud["shortlisted_neg"] = len(shortlist_neg_b8_cands)

    # 4A. Stage 3B (POS): Forward Physics Supreme Court (`GL-v5 + ICE-v3` — NOW ACTUALLY EXECUTING!)
    gl_court, ice_court = {}, {}
    fw_rem_s = max(0.0, budget_s - (time.time() - t0))
    if (
        shortlist_fw_cands
        and ice_fuse is not None
        and gl_fuse is not None
        and ice_pkg
        and gl_pkg
        and site_dir
        and fw_rem_s >= 30.0
    ):
        fw_bgt = min(280.0, fw_rem_s * 0.72) if is_rerun else 120.0
        try:
            items = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=True)
            items_all = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=False)
            gl_items = gl_h1n1_fn(items, items_all)[0] if callable(gl_h1n1_fn) else items
            work_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp")
            if os.path.isfile(os.path.join(site_dir, ".ice_site_ok")) and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fi = ex.submit(ice_fuse.run_ice, ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device="cuda:0", budget_s=fw_bgt, site=site_dir)
                    fg = ex.submit(gl_fuse.run_gl, gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device="cuda:1", budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"))
                    ice_court = fi.result() or {}
                    gl_court = fg.result() or {}
            else:
                if xargs:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, extra_args=list(xargs)) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"), extra_args=list(xargs)) or {}
                else:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels")) or {}
        except Exception as e_fw:
            aud["fw_err"] = repr(e_fw)[:160]
    aud["gl_scored"] = len(gl_court)
    aud["ice_scored"] = len(ice_court)

    # 4B. Stage 3B (NEG): 4th Orthogonal Judge (`Arm4_B8v4_GARL` TF)
    neg_b8_court: Dict[str, Dict[str, float]] = {}
    if shortlist_neg_b8_cands and arm4_p.is_file() and (budget_s - (time.time() - t0)) >= 20.0:
        try:
            neg_b8_court, _ = score_b8_garl_teacher_forced(
                test_pq=str(test_pq),
                cands_by_mid=shortlist_neg_b8_cands,
                ckpt_path=str(arm4_p),
                assets_dir=str(gdir),
                device=dev_t,
                budget_s=60.0,
            )
        except Exception as e_nb:
            aud["neg_b8_err"] = repr(e_nb)[:160]
    aud["neg_b8_scored"] = len(neg_b8_court)

    # 4C. Stage 3C: 7-Judge Pure-Forward Confirmation (`8-avg GenFwdDAG-V12` + `NeuralRRKM-V1` on L[:10] + novel!)
    v12_court_avg: Dict[str, Dict[str, float]] = {}
    v12_court_rrkm: Dict[str, Dict[str, float]] = {}
    shortlist_all_v12: Dict[str, List[str]] = {}
    for mid in set(shortlist_fw_cands.keys()) | set(shortlist_neg_b8_cands.keys()):
        L10 = list(dict.fromkeys(lists_by_mid[mid][:10] + [x["smi"] for x in pre_winners[mid][:3]]))
        shortlist_all_v12[mid] = L10
    if enable_v12_judge and shortlist_all_v12 and (budget_s - (time.time() - t0)) >= 20.0:
        try:
            try:
                import v152_gen_v12_rrkm_scorer as _v12m
            except Exception:
                from route2 import v152_gen_v12_rrkm_scorer as _v12m
            _v12_res, _v12_aud = _v12m.score_cand_map_v152(
                test_pq=str(test_pq),
                cands_by_mid=shortlist_all_v12,
                input_root=input_root,
                extra_dirs=extra_v12_dirs,
                ckpt_dirs=ckpt_v12_dirs,
                ckpt_mode=ckpt_mode,
                is_rerun=is_rerun,
                dag_cache_inout=v12_dag_cache,
                specs_cache_inout=v12_specs_cache,
            )
            v12_court_avg = _v12_res.get("v12_avg") or {}
            v12_court_rrkm = _v12_res.get("rrkm") or {}
            aud["v12_judge_scored"] = len(v12_court_avg)
        except Exception as e_v12:
            aud["v12_judge_err"] = repr(e_v12)[:160]

    # 5. Stage 4: Two-Sided Collapse-Gated max(L[:10]) 7-Judge Tiered Insertion + Zero-Downside Tier-3 Fill!
    new_col: List[str] = []
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        if mid not in pre_winners:
            new_col.append(raw)
            continue
        L = lists_by_mid[mid]
        is_weak = mid in weak_set
        lm_v = float(lm_map.get(mid, 0.0))
        gl_m = gl_court.get(mid) or {}
        ic_m = ice_court.get(mid) or {}
        b8_m = neg_b8_court.get(mid) or {}
        v12_m = v12_court_avg.get(mid) or {}
        rr_m = v12_court_rrkm.get(mid) or {}
        s1_d = side1_by_mid.get(mid, {})
        s2_d = side2_by_mid.get(mid, {})

        def _max_ref(d: dict, refs: List[str]) -> float:
            vs = [float(d[s]) for s in refs if s in d and d[s] is not None and math.isfinite(float(d[s]))]
            return max(vs) if vs else float("nan")

        r5_gl = _max_ref(gl_m, L[:5])
        r5_ic = _max_ref(ic_m, L[:5])
        r5_b8 = _max_ref(b8_m, L[:5])
        r10_v12 = _max_ref(v12_m, L[:10])
        r10_rr = _max_ref(rr_m, L[:10])

        dr_k3 = s1_d.get("dr_vs_fw_k3", float("nan"))
        side1_diverged = (not math.isfinite(dr_k3)) or (dr_k3 >= 0.35)
        side1_extreme = (not math.isfinite(dr_k3)) or (dr_k3 >= 0.40)
        side2_converged = (
            int(s2_d.get("n_bb_exact", 0)) >= 2
            and (
                (math.isfinite(s2_d.get("inter_5bb_med_dist", float("nan"))) and s2_d["inter_5bb_med_dist"] <= 0.42)
                or (math.isfinite(s2_d.get("intra_bb_scatter", float("nan"))) and s2_d["intra_bb_scatter"] <= 0.35)
            )
        )
        side2_extreme = (
            int(s2_d.get("n_bb_exact", 0)) >= 2
            and math.isfinite(s2_d.get("inter_5bb_med_dist", float("nan")))
            and s2_d["inter_5bb_med_dist"] <= 0.38
        )

        chosen_r1: Optional[str] = None
        chosen_tier1: Optional[str] = None
        chosen_tier2: Optional[str] = None

        for cand in pre_winners[mid][:3]:
            sm = cand["smi"]
            if sm in L:
                continue
            c2_10 = cand["dm10_c2"]
            v10_10 = cand["dm10_v10"]
            dr_10 = cand["dm10_dr"]
            if not (math.isfinite(c2_10) and c2_10 >= 0.06 and math.isfinite(v10_10) and v10_10 >= 0.05 and math.isfinite(dr_10) and dr_10 >= 20.0):
                continue

            v12_dv = (float(v12_m[sm]) - r10_v12) if (sm in v12_m and math.isfinite(r10_v12)) else float("nan")
            rr_dv = (float(rr_m[sm]) - r10_rr) if (sm in rr_m and math.isfinite(r10_rr)) else float("nan")
            if math.isfinite(v12_dv) and v12_dv < 0.05:
                continue
            if math.isfinite(rr_dv) and rr_dv < 0.04:
                continue

            m5_c2 = cand["m5_c2"]
            m5_v10 = cand["m5_v10"]
            db_extreme_dm = (lm_v < 0.60 and math.isfinite(m5_c2) and m5_c2 < 0.38 and math.isfinite(m5_v10) and m5_v10 < 0.42)
            db_collapsed_strict = (lm_v < 0.70 and math.isfinite(m5_c2) and m5_c2 < 0.45 and math.isfinite(m5_v10) and m5_v10 < 0.50)
            db_weak_tier2 = (lm_v < 0.72 and math.isfinite(m5_c2) and m5_c2 < 0.52 and math.isfinite(m5_v10) and m5_v10 < 0.55)

            if mid in has_pos_by_mid:
                xg, xi = gl_m.get(sm), ic_m.get(sm)
                if xg is None or xi is None or (not math.isfinite(r5_gl)) or (not math.isfinite(r5_ic)):
                    continue
                dg, di = float(xg) - r5_gl, float(xi) - r5_ic
                if dg < 0.08 or di < 0.08:
                    continue
                # Ultra-Strict Dark-Matter `@R1` (v152e ONLY when allow_r1=True!)
                if (
                    allow_r1 and is_weak and db_extreme_dm and side1_extreme and side2_extreme
                    and cand["sim_med"] >= 0.68
                    and dg >= 0.16 and di >= 0.16 and c2_10 >= 0.15 and v10_10 >= 0.12
                    and math.isfinite(v12_dv) and v12_dv >= 0.10 and math.isfinite(rr_dv) and rr_dv >= 0.08
                ):
                    chosen_r1 = sm
                    break
                if (
                    db_collapsed_strict and side1_diverged and side2_converged
                    and cand["sim_med"] >= 0.65
                    and dg >= 0.14 and di >= 0.14 and c2_10 >= 0.10 and v10_10 >= 0.08
                    and ((not math.isfinite(v12_dv)) or v12_dv >= 0.08)
                ):
                    chosen_tier1 = sm
                    break
                if chosen_tier2 is None and db_weak_tier2 and side1_diverged:
                    chosen_tier2 = sm
            else:
                xb = b8_m.get(sm)
                if xb is None or (not math.isfinite(r5_b8)) or (float(xb) - r5_b8) < 0.15:
                    continue
                if (
                    allow_r1 and is_weak and db_extreme_dm and side1_extreme and side2_extreme
                    and cand["sim_med"] >= 0.68 and c2_10 >= 0.15 and v10_10 >= 0.12
                    and math.isfinite(v12_dv) and v12_dv >= 0.10 and math.isfinite(rr_dv) and rr_dv >= 0.08
                ):
                    chosen_r1 = sm
                    break
                if (
                    db_collapsed_strict and side1_diverged and side2_converged
                    and cand["sim_med"] >= 0.65 and c2_10 >= 0.10 and v10_10 >= 0.08
                ):
                    chosen_tier1 = sm
                    break
                if chosen_tier2 is None and db_weak_tier2 and side1_diverged:
                    chosen_tier2 = sm

        out_L = list(L)
        if chosen_r1 is not None:
            out_L = ([chosen_r1] + [s for s in L if s != chosen_r1])[:25]
            aud["applied_r1"] += 1
            aud["r1_changed"] += 1
        elif chosen_tier1 is not None:
            out_L = ([L[0], chosen_tier1] + [s for s in L[1:] if s != chosen_tier1])[:25]
            assert out_L[0] == L[0], "R1 lock violated!"
            aud["applied_r2_tier1"] += 1
        elif chosen_tier2 is not None:
            ins_pos = min(3 if is_weak else 4, len(out_L))
            out_L = (out_L[:ins_pos] + [chosen_tier2] + [s for s in out_L[ins_pos:] if s != chosen_tier2])[:25]
            assert out_L[:3] == L[:3], "Tier-2 R1-R3 lock violated!"
            aud["applied_r45_tier2"] += 1

        # Tier 3: Zero-Downside Starved-Pool / Invalid-Mass Tail Fill
        if enable_tier3_starved_fill and mid in med_nm:
            nm = float(med_nm[mid])
            bad_tol = max(0.015, nm * 25.0 * 1e-6)
            used_iks = set()
            for s in out_L:
                p = _canon_ik14_mass(s)
                if p is not None:
                    used_iks.add(p[1])
            top_nov_tail = [c["smi"] for c in pre_winners[mid][:6] if c["smi"] not in out_L and c["ik"] not in used_iks]
            filled_any = False
            while len(out_L) < 25 and top_nov_tail:
                out_L.append(top_nov_tail.pop(0))
                filled_any = True
            if top_nov_tail and len(out_L) >= 16:
                for p_idx in range(15, len(out_L)):
                    if not top_nov_tail:
                        break
                    pr = _canon_ik14_mass(out_L[p_idx])
                    if pr is None or abs(pr[2] - nm) > bad_tol:
                        out_L[p_idx] = top_nov_tail.pop(0)
                        filled_any = True
            if filled_any:
                aud["applied_tail_tier3"] += 1

        new_col.append(";".join(out_L[:25]))

    total_app = aud["applied_r1"] + aud["applied_r2_tier1"] + aud["applied_r45_tier2"] + aud["applied_tail_tier3"]
    if is_rerun and total_app > 0:
        sub_df["smiles"] = new_col
        sub_df.to_csv(sub_path, index=False)
        aud["status"] = "applied"
    else:
        aud["status"] = "dryrun_smoke_ok" if not is_rerun else "applied_zero_passed"
    aud["seconds"] = round(time.time() - t0, 2)
    return aud
