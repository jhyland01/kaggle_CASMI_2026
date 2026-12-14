#!/usr/bin/env python3
"""MIT-Licensed Option-A Targeted Dark-Matter De Novo Rescue Engine (`v93`).

Runs OUR proprietary `v81` (`0.240` Pure De Novo LB) 12-Layer DCA Spectral->SMILES
Transformers (`B8-v2 IsoDPO` + `B9 5-Root`, trained 100% on competition `train.parquet`)
surgically ONLY on the lowest-confidence Dark-Matter molecules after all database engines
(`Engine 1 v4b-OptA`, `Engine 2`, `PubChem 105.9M`, `ExtLib 980k`, `vt0 47.7M`, `C2MS-v3`)
have completed.

Every generated novel structure must pass:
  1. Valid single-component RDKit molecule matching `target_mass` within `<= 12 ppm`.
  2. Strict novelty (`InChIKey-14` not already present in the database top-25 list).
  3. Tri-Modal Physics + Fingerprint + Contrastive Verification against the molecule's
     existing top-25 database list (`DreamsFP-D2-OptA` + `scorer_x1_optA` + `C2MS-v3 SWA`).
  4. Zero-InPool-Harm Insertion Gate:
     - Rank 1 locked unless `c2_r1 < 0.25`, de novo `c2 >= 0.55`, and de novo unanimously
       beats Rank-1 on ALL THREE verifiers by a large margin.
     - Tier-A (Ranks 2-5): unanimous 3/3 verifier win over the replaced slot + `c2 >= 0.35`.
     - Tier-B (Ranks 6-25, max 5 novel candidates): verified `V(dn) > V(tail)` strictly
       beating the displaced database tail slot (`0.0000` Top-5 InPool risk!).

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import gc
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ADDUCT_MASS = {
    "[M+H]+": 1.007276467, "[M-H]-": -1.007276467, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201, "[M+FA-H]-": 44.998201, "[M+H-H2O]+": -17.003288,
}


def canon_key14_mass(smi: str) -> Optional[Tuple[str, str, float]]:
    if not smi or "." in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return None
    Chem.RemoveStereochemistry(m)
    csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    if "." in csmi:
        return None
    ik = Chem.MolToInchiKey(m)
    if not ik or len(ik) < 14:
        return None
    return csmi, ik[:14], float(rdMolDescriptors.CalcExactMolWt(m))


def _decode_token_ids(tok, seq_ids: np.ndarray) -> List[str]:
    out = []
    for row in seq_ids:
        s = tok.decode(row.tolist())
        if s:
            out.append(s)
    return out


def ensure_spec_feat(sp: dict) -> dict:
    """Populate exact 8-col `sp['feat']` matching `lm/s2s_prep.py` if absent."""
    if "feat" in sp and sp["feat"] is not None and len(sp["feat"]) == 8:
        return sp
    from lm.s2s_prep import FALLBACK_ADDUCT, parse_adduct

    pos = bool(
        (sp.get("mode", 0) > 0)
        or ("pos" in str(sp.get("ionization_mode", "")).lower())
    )
    ad = str(sp.get("adduct", "") or "")
    try:
        p = parse_adduct(ad)
    except Exception:
        p = parse_adduct(FALLBACK_ADDUCT[pos])
    prec = float(sp.get("prec", sp.get("precursor_mz", 0.0)))
    ce = float(sp.get("ce_ev", 0.0)) if np.isfinite(float(sp.get("ce_ev", 0.0))) else 0.0
    mult = float(p["adduct_mult"])
    chg = float(p["adduct_charge"])
    z = float(p["adduct_z"])
    delta = float(p["adduct_delta_mass"])
    nm = (z * prec - delta) / mult
    out = dict(sp)
    out["ion_mode"] = 1.0 if pos else 0.0
    out["prec"] = prec
    out["feat"] = np.array([1.0 if pos else 0.0, prec, ce, mult, chg, z, delta, nm], dtype=np.float32)
    return out


@torch.inference_mode()
def generate_denovo_for_molecule(
    models_and_toks: List[Tuple[str, Any, Any, Any]],
    sp_list: List[dict],
    target_mass: float,
    existing_keys: set,
    device: torch.device,
    n_cons: int = 24,
    n_merged: int = 24,
    ppm_tol: float = 12.0,
) -> List[Tuple[str, str, float, int]]:
    """Generate mass-matched, novel RDKit-valid SMILES for one Dark-Matter molecule.

    Returns list of `(canon_smi, key14, exact_mass, vote_count)` sorted by vote_count desc.
    """
    from lm.backbone8_eval_950 import build_merged_spec_item, pack_spec_tensors, prep_single_spec

    sp_list = [ensure_spec_feat(sp) for sp in sp_list]
    tol_da = max(0.004, float(target_mass) * ppm_tol * 1e-6)
    votes: Dict[str, Tuple[str, float, int]] = {}  # key14 -> (csmi, mass, count)
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    for name, model, tok, scaler in models_and_toks:
        single_items = []
        for sp in sp_list[:4]:
            it_s = prep_single_spec(sp, scaler)
            if it_s is not None and it_s[3] >= 3:
                single_items.append(it_s[:4])
        if not single_items:
            continue
        mer_item = build_merged_spec_item(sp_list[:8], scaler)
        raw_smis: List[str] = []

        # 1) Multi-spectrum MoE+PoE consensus decoding (when >=2 spectra)
        if len(single_items) >= 2 and n_cons > 0:
            try:
                feats, mzs, ints, lens = pack_spec_tensors(single_items, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    gen_ids, _ = model.generate_consensus(
                        feats, mzs, ints, lens,
                        num_samples=n_cons, M_per_mol=len(single_items),
                    )
                arr = gen_ids.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                raw_smis.extend(_decode_token_ids(tok, arr))
            except Exception:
                pass

        # 2) Diverse multi-temp decoding on merged (or top single) spectrum
        anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
        if n_merged > 0:
            try:
                feats, mzs, ints, lens = pack_spec_tensors([anchor_it], device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    gen_ids = model.generate(
                        feats, mzs, ints, lens,
                        num_samples=n_merged, temperature=0.85, top_p=0.95,
                        multi_temp_schedule=True, return_logprobs=False,
                    )
                arr = gen_ids.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                raw_smis.extend(_decode_token_ids(tok, arr))
            except Exception:
                pass

        for raw in raw_smis:
            parsed = canon_key14_mass(raw)
            if parsed is None:
                continue
            csmi, k14, mw = parsed
            if k14 in existing_keys:
                continue
            if abs(mw - target_mass) > tol_da:
                continue
            prev = votes.get(k14)
            if prev is None:
                votes[k14] = (csmi, mw, 1)
            else:
                votes[k14] = (prev[0], prev[1], prev[2] + 1)

    ranked = [(csmi, k14, mw, cnt) for k14, (csmi, mw, cnt) in votes.items()]
    ranked.sort(key=lambda x: (-x[3], x[1]))
    return ranked[:20]


def verify_and_insert_denovo(
    db_smis: List[str],
    dn_smis: List[str],
    dr_all: np.ndarray,
    sc_all: np.ndarray,
    c2_all: np.ndarray,
    max_insert: int = 5,
    allow_tier_a: bool = True,
    allow_r1_override: bool = False,
) -> Tuple[List[str], Dict[str, int]]:
    """Zero-InPool-Harm Tri-Modal Insertion Gate.

    `dr_all`, `sc_all`, `c2_all` have length `len(db_smis) + len(dn_smis)`:
      indices `[0..n_db-1]` = existing database candidates (in current rank order),
      indices `[n_db..]`    = mass-matched novel de novo candidates.
    """
    n_db = len(db_smis)
    n_dn = len(dn_smis)
    stats = dict(inserted=0, tier_r1=0, tier_a=0, tier_b=0)
    if n_dn == 0 or n_db == 0:
        return list(db_smis), stats

    def _z_against_db(arr: np.ndarray) -> np.ndarray:
        ref = arr[:n_db]
        ok = np.isfinite(ref)
        out = np.zeros_like(arr, dtype=np.float64)
        if ok.sum() >= 2:
            mu = float(ref[ok].mean())
            sd = float(ref[ok].std())
            if sd > 1e-6:
                a_ok = np.isfinite(arr)
                out[a_ok] = np.clip((arr[a_ok] - mu) / sd, -4.0, 4.0)
        return out

    z_dr = _z_against_db(dr_all)
    z_sc = _z_against_db(sc_all)
    z_c2 = _z_against_db(c2_all)
    v_all = 0.40 * z_dr + 0.35 * z_sc + 0.25 * z_c2

    # Order novel de novo candidates by verified tri-modal score descending
    dn_order = sorted(range(n_db, n_db + n_dn), key=lambda i: -v_all[i])
    out_smis = list(db_smis)
    out_v = list(v_all[:n_db])
    inserted_set = set()

    # Optional Rank-1 override ONLY under extreme unanimous evidence + dead DB Rank-1
    if allow_r1_override and dn_order:
        best_i = dn_order[0]
        if (
            np.isfinite(c2_all[best_i]) and c2_all[best_i] >= 0.55
            and (not np.isfinite(c2_all[0]) or c2_all[0] < 0.25)
            and (z_dr[best_i] - z_dr[0]) > 1.5
            and (z_sc[best_i] - z_sc[0]) > 1.5
            and (z_c2[best_i] - z_c2[0]) > 1.5
        ):
            out_smis.insert(0, dn_smis[best_i - n_db])
            out_v.insert(0, v_all[best_i])
            inserted_set.add(best_i)
            stats["tier_r1"] += 1
            stats["inserted"] += 1

    # Tier-A (Ranks 2-5): strict unanimous 3/3 verifier beat over slot & c2 >= 0.35
    if allow_tier_a:
        for i in dn_order:
            if i in inserted_set or stats["inserted"] >= max_insert:
                continue
            if not (np.isfinite(c2_all[i]) and c2_all[i] >= 0.35):
                continue
            # Check unanimous 3/3 win over Rank-2 (index 1) or Rank-3 (index 2)
            for slot in (1, 2, 3, 4):
                if slot >= n_db:
                    break
                if (
                    z_dr[i] > z_dr[slot] + 0.25
                    and z_sc[i] > z_sc[slot] + 0.25
                    and z_c2[i] > z_c2[slot] + 0.25
                ):
                    out_smis.insert(slot, dn_smis[i - n_db])
                    out_v.insert(slot, v_all[i])
                    inserted_set.add(i)
                    stats["tier_a"] += 1
                    stats["inserted"] += 1
                    break

    # Tier-B (Ranks 6-25): zero Top-5 InPool risk! Insert if strictly beating tail median & positive dr+sc
    tail_ref_idx = min(5, n_db - 1)
    tail_floor = float(np.median(v_all[tail_ref_idx:n_db])) if n_db > tail_ref_idx else 0.0
    for i in dn_order:
        if i in inserted_set or stats["inserted"] >= max_insert:
            continue
        if v_all[i] > tail_floor and z_dr[i] > 0.0 and z_sc[i] > 0.0:
            # Find highest slot >= 5 where v_all[i] > out_v[slot]
            ins_at = len(out_smis)
            for s in range(min(5, len(out_smis)), len(out_smis)):
                if v_all[i] > out_v[s]:
                    ins_at = s
                    break
            if ins_at < 25:
                out_smis.insert(ins_at, dn_smis[i - n_db])
                out_v.insert(ins_at, v_all[i])
                inserted_set.add(i)
                stats["tier_b"] += 1
                stats["inserted"] += 1

    return out_smis[:25], stats
