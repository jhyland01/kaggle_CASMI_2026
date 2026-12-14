"""Constituent #3 (v84): Calibrated Empirical Priors (`DocPrior` + NP Provenance + `E180X` Synthetic Demotion)
+ C2MS/FPNet-Margin-Upgraded `UNIQ 1.1` Global Cohort Structure Uniqueness Assignment.
"""
from __future__ import annotations

import glob
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def _find_files(roots: Sequence[str], pat: str) -> List[str]:
    out = []
    for rt in roots:
        for p in glob.glob(str(Path(rt) / "**" / pat), recursive=True):
            if "sample_submission" not in p.replace("\\", "/").split("/"):
                out.append(p)
    return sorted(out, key=len)


def load_v84_candidate_priors(
    unions_by_mid: Dict[str, Dict[str, dict]],
    input_roots: Optional[List[str]] = None,
) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, Any]]:
    """Load calibrated `DocPrior` (`pool_popularity.csv`) and NP provenance (`natural_products.parquet`)
    strictly for the union candidate keys present across active molecules (<3s CPU, <50 MB RAM!)."""
    t0 = time.time()
    roots = input_roots if input_roots is not None else ["/kaggle/input"]
    needed_keys: Set[str] = {k for um in unions_by_mid.values() for k in um.keys()}
    audit: Dict[str, Any] = {"n_needed_keys": len(needed_keys), "pop_loaded": False, "npk_loaded": False}
    if not needed_keys:
        return {}, audit

    pop_map: Dict[str, dict] = {}
    pop_hits = _find_files(roots, "pool_popularity.csv")
    if pop_hits:
        try:
            use_cols = [
                "inchikey14", "pop", "np_coconut", "np_lotus", "np_npatlas",
                "src_natural_product", "src_metabolite_pathway", "src_chebi", "src_lipidmaps", "src_chemical_vendor",
            ]
            # Stream in chunks so RAM stays tiny!
            for chunk in pd.read_csv(pop_hits[0], usecols=lambda c: c in use_cols, chunksize=200_000):
                ks = chunk["inchikey14"].astype(str).str[:14]
                sub = chunk[ks.isin(needed_keys)]
                if len(sub) == 0:
                    continue
                for r in sub.itertuples(index=False):
                    k = str(r.inchikey14)[:14]
                    pv = float(r.pop) if (hasattr(r, "pop") and np.isfinite(r.pop)) else 0.0
                    is_np = int(
                        bool(getattr(r, "np_coconut", 0))
                        or bool(getattr(r, "np_lotus", 0))
                        or bool(getattr(r, "np_npatlas", 0))
                        or bool(getattr(r, "src_natural_product", 0))
                    )
                    is_bio = int(
                        bool(getattr(r, "src_metabolite_pathway", 0))
                        or bool(getattr(r, "src_chebi", 0))
                        or bool(getattr(r, "src_lipidmaps", 0))
                    )
                    pop_map[k] = {"pop": pv, "is_np": is_np, "is_bio": is_bio, "is_vendor": int(bool(getattr(r, "src_chemical_vendor", 0)))}
            audit["pop_loaded"] = True; audit["pop_matched"] = len(pop_map)
        except Exception as exc:
            audit["pop_error"] = repr(exc)

    np_keys: Set[str] = set()
    np_norg: Dict[str, int] = {}
    npk_hits = _find_files(roots, "natural_products.parquet")
    if npk_hits:
        try:
            try:
                npk = pd.read_parquet(npk_hits[0], columns=["scorer_key", "ik14", "n_organisms"])
            except Exception:
                npk = pd.read_parquet(npk_hits[0], columns=["scorer_key", "ik14"])
            has_no = "n_organisms" in npk.columns
            sk_s = npk["scorer_key"].dropna().astype(str).str[:14]
            ik_s = npk["ik14"].dropna().astype(str).str[:14]
            np_keys = (set(sk_s) & needed_keys) | (set(ik_s) & needed_keys)
            if has_no and np_keys:
                sub_npk = npk[npk["scorer_key"].astype(str).str[:14].isin(np_keys) | npk["ik14"].astype(str).str[:14].isin(np_keys)]
                for r in sub_npk.itertuples(index=False):
                    no = int(r.n_organisms) if pd.notna(r.n_organisms) else 0
                    for cv in (r.scorer_key, r.ik14):
                        if pd.notna(cv):
                            k = str(cv)[:14]
                            if k in np_keys and no > np_norg.get(k, -1):
                                np_norg[k] = no
            audit["npk_loaded"] = True; audit["npk_matched"] = len(np_keys); audit["npk_norg_nonzero"] = sum(1 for v in np_norg.values() if v > 0)
        except Exception as exc:
            audit["npk_error"] = repr(exc)

    out: Dict[str, Dict[str, dict]] = {}
    for ms, um in unions_by_mid.items():
        md = {}
        for k, c in um.items():
            pm = pop_map.get(k)
            is_coco_src = int(c.get("pool_src", 0) in (2, 3))
            n_org = int(np_norg.get(k, 0))
            if pm is not None:
                md[k] = {
                    "pop": pm["pop"],
                    "in_npk": int(pm["is_np"] or (k in np_keys) or is_coco_src),
                    "n_org": n_org,
                    "is_bio": pm["is_bio"],
                    "is_vendor": pm["is_vendor"],
                }
            else:
                md[k] = {
                    "pop": 0.0,
                    "in_npk": int((k in np_keys) or is_coco_src),
                    "n_org": n_org,
                    "is_bio": 0,
                    "is_vendor": 0,
                }
        out[ms] = md
    audit["wall_sec"] = round(time.time() - t0, 1)
    return out, audit


def apply_v84_margin_uniq(
    ranked_by_mid: Dict[str, List[Tuple[str, str, str]]],
    scores_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    protected_t1_mids: Optional[Set[str]] = None,
    max_rounds: int = 4,
) -> Tuple[Dict[str, List[Tuple[str, str, str]]], Dict[str, Any]]:
    """C2MS/FPNet-Margin-Upgraded `UNIQ 1.1` Global Cohort Uniqueness Assignment.

    Every `molecule_id` in CASMI 2026 represents a distinct chemical structure. When >=2 test molecules
    predict the identical connectivity InChIKey-14 at Rank 1, keep Rank 1 for the molecule with the
    highest calibrated confidence margin (`Rank1_score - Rank2_score`, with `v82` Tier-1 spectral library
    hits given infinite protection priority!) and swap each colliding loser's Rank 1 with its best
    non-colliding runner-up (typically Rank 2!).
    """
    out = {m: list(v) for m, v in ranked_by_mid.items()}
    prot = set(str(m) for m in (protected_t1_mids or ()))
    scores = scores_by_mid or {}
    total_collisions = 0
    total_swaps = 0

    def _r1_priority(m: str) -> Tuple[int, float]:
        ls = out.get(m, [])
        if not ls:
            return (0, -1e9)
        is_t1 = 1 if (m in prot or str(ls[0][2]).startswith("v82_lib1")) else 0
        sc = scores.get(m, {})
        k0 = ls[0][1]
        s0 = float(sc.get(k0, 0.0))
        s1 = float(sc.get(ls[1][1], s0 - 0.5)) if len(ls) >= 2 else (s0 - 1.0)
        return (is_t1, s0 - s1)

    for _rnd in range(max_rounds):
        groups: Dict[str, List[str]] = defaultdict(list)
        for m, ls in out.items():
            if ls and ls[0][1]:
                groups[ls[0][1]].append(m)
        colls = {k: ms for k, ms in groups.items() if len(ms) >= 2}
        if not colls:
            break
        if _rnd == 0:
            total_collisions = len(colls)
        claimed_r1 = set(groups.keys())
        swaps_this_round = 0
        for k_col, ms in colls.items():
            ms_s = sorted(ms, key=_r1_priority, reverse=True)
            # Winner ms_s[0] keeps k_col at Rank 1; demote colliding losers (unless also a Tier-1 exact spectral match!)
            for loser in ms_s[1:]:
                if loser in prot:
                    continue
                ls = out[loser]
                if len(ls) < 2:
                    continue
                # Find highest-ranked alternative (within top 5) not already claimed at Rank 1!
                pick = None
                for j in range(1, min(len(ls), 6)):
                    if ls[j][1] and ls[j][1] not in claimed_r1:
                        pick = j; break
                if pick is None:
                    pick = 1
                new_ls_raw = [ls[pick]] + ls[:pick] + ls[pick + 1:]
                seen_s_u, new_ls = set(), []
                for item in new_ls_raw:
                    if item[0] not in seen_s_u:
                        seen_s_u.add(item[0]); new_ls.append(item)
                    if len(new_ls) >= 25:
                        break
                out[loser] = new_ls
                if new_ls[0][1]:
                    claimed_r1.add(new_ls[0][1])
                swaps_this_round += 1; total_swaps += 1
        if swaps_this_round == 0:
            break
    return out, {"initial_r1_collisions": total_collisions, "total_r1_swaps": total_swaps}
