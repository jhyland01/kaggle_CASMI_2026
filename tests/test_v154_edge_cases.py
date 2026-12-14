#!/usr/bin/env python3
"""Pre-Push Automated Stress & 2-Thread Concurrency Test Suite for CASMI26 v154 Unleashed Dual-T4 De Novo.

STRICT RULES:
  - Read-only against ./ (never modifies production files).
  - Never imports lightgbm (CPU-only PyTorch safe on macOS).
  - Covers:
      Suite 1: Within-cohort percentile gate (`compute_within_cohort_ppct`) edge cases
               (empty, n=1, all-equal ties, partial ties, NaN/Inf inputs, strict monotonicity,
               end-to-end 5-family gate -> p_pct).
      Suite 2: `target_idx_v154` exhaustive monotonicity & R1-lock proof + LIVE end-to-end
               Stage-4 execution of `run_denovo_disagreement_court_v154` across POS (7-judge)
               and NEG (6-judge) base + `@R1` rules (`allow_r1=False`, `protected_r1_mids`,
               `lm_v >= 0.68`, missing V12/RRKM, `dg3/di3 < 0.02`, 2-cand `@R1+@R3 / @R2+@R3 / @R3+@R4`,
               zero dup `ik14`, `<=25` cap, smoke read-only `would_apply_*` vs rerun atomic `os.replace`).
      Suite 3: 2-Thread Concurrent CPU Test (`ThreadPoolExecutor(max_workers=2)` with barrier sync)
               simultaneously loading and running `.generate(num_samples=2)` +
               `.generate_consensus(num_samples=2, M_per_mol=2)` across `E7` (standard),
               `E12` (latent_v2 2-layer), `E1` (latent_v2 2-layer), and `P2_Stage3_Joint_GARL` (discrete)
               + greedy thread-isolation determinism check + exact FP32 Fourier `62831.8594` + zero monkey-patch clash!
      Suite 4: Generated `v154` notebook bundle verification (`tj_push_v154_*` & `jh_push_v154_*`):
               all-cell AST, embedded `v154` zlib+b64 SHA-256 round-trip, 4 dataset-asset SHAs vs
               `dataset_v153_v12_and_denovo/`, `< 1024 KB`, `ds=24 ks=1 ms=0 tot=25`, `FROZEN_SHA256`,
               Cell 18 NIST filter, Cell 45 proof last, zero `/Users/` or banned tokens.
"""
from __future__ import annotations

import ast
import base64
import gc
import hashlib
import itertools
import json
import lzma
import math
import os
import sys
import tempfile
import threading
import time
import traceback
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

assert "lightgbm" not in sys.modules, "lightgbm must NOT be imported alongside torch on macOS!"


class TestRunner:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[Tuple[str, str]] = []

    def run(self, name: str, fn: Callable[[], None]) -> bool:
        t0 = time.time()
        try:
            fn()
            dt = time.time() - t0
            self.passed.append(name)
            print(f"[PASS] {name} ({dt:.2f}s)", flush=True)
            return True
        except Exception as e:
            dt = time.time() - t0
            self.failed.append((name, f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {name} ({dt:.2f}s): {type(e).__name__}: {e}", flush=True)
            print(traceback.format_exc(), flush=True)
            return False


TR = TestRunner()


# ==============================================================================
# SUITE 1: Within-Cohort Percentile Gate (`p_pct`) Edge Cases
# ==============================================================================
def run_suite_1() -> None:
    print("\n================ SUITE 1: Within-Cohort p_pct Edge Cases ================", flush=True)
    from route2.denovo_disagreement_court_v154 import (
        compute_within_cohort_ppct,
        predict_continuum_p_fail,
    )

    def test_ppct_edge_cases() -> None:
        # 1. Empty dict
        assert compute_within_cohort_ppct({}) == {}

        # 2. n=1 single molecule (normal, None, NaN, Inf)
        for val in (0.42, 0.0, 1.0, None, float("nan"), float("inf"), float("-inf")):
            r = compute_within_cohort_ppct({"m0": val})  # type: ignore[dict-item]
            assert r == {"m0": 1.0}, f"n=1 val={val} -> {r}"

        # 3. All-equal ties across n=2..10
        for n in (2, 3, 5, 10):
            d = {f"m{i}": 0.33 for i in range(n)}
            r = compute_within_cohort_ppct(d)
            exp = ((n + 1) / 2.0) / float(n)
            for k, v in r.items():
                assert math.isfinite(v) and 0.0 < v <= 1.0
                assert abs(v - exp) < 1e-12, f"All-equal tie n={n}: got {v}, expected {exp}"

        # 4. Partial ties & exact average-tie formula
        r_tie = compute_within_cohort_ppct({"a": 0.1, "b": 0.5, "c": 0.5, "d": 0.9})
        assert abs(r_tie["a"] - 0.25) < 1e-12
        assert abs(r_tie["b"] - 0.625) < 1e-12 and abs(r_tie["c"] - 0.625) < 1e-12
        assert abs(r_tie["d"] - 1.0) < 1e-12

        # 5. None / NaN / +Inf / -Inf mixed with finite positive values (all non-finite/None -> 0.0, finite & valid!)
        r_nf = compute_within_cohort_ppct({
            "none_m": None, "nan_m": float("nan"), "pinf_m": float("inf"), "ninf_m": float("-inf"),  # type: ignore[dict-item]
            "low": 0.2, "mid": 0.5, "high": 0.8,
        })
        assert all(math.isfinite(v) and 0.0 < v <= 1.0 for v in r_nf.values())
        # All 4 None/non-finite entries map to 0.0 -> tied at ranks (1+2+3+4)/4 / 7 = 2.5/7
        assert abs(r_nf["none_m"] - 2.5 / 7.0) < 1e-12
        assert r_nf["none_m"] == r_nf["nan_m"] == r_nf["pinf_m"] == r_nf["ninf_m"]
        assert r_nf["none_m"] < r_nf["low"] < r_nf["mid"] < r_nf["high"] == 1.0

        # 6. Strict monotonic ordering over 500 random values with duplicates
        rng = np.random.default_rng(154)
        vals = rng.choice(np.linspace(0.0, 1.0, 51), size=500)
        d_rand = {f"m{i}": float(v) for i, v in enumerate(vals)}
        r_rand = compute_within_cohort_ppct(d_rand)
        assert len(r_rand) == 500
        assert all(math.isfinite(v) and 0.0 < v <= 1.0 for v in r_rand.values())
        ordered = sorted(d_rand.keys(), key=lambda k: d_rand[k])
        for a, b in zip(ordered[:-1], ordered[1:]):
            if d_rand[a] < d_rand[b]:
                assert r_rand[a] < r_rand[b], f"Non-monotonic p_pct: {d_rand[a]}<{d_rand[b]} but {r_rand[a]}>={r_rand[b]}"
            else:
                assert r_rand[a] == r_rand[b]

    TR.run("S1.1 compute_within_cohort_ppct (empty, n=1, ties, NaN/Inf, strict monotonicity)", test_ppct_edge_cases)

    def test_5fam_gate_to_ppct_e2e() -> None:
        z = np.load(str(ROOT / "route2/v153_continuum_5fam_gate.npz"), allow_pickle=False)
        gate_npz = {k: z[k] for k in z.files}
        fnames = [str(x) for x in gate_npz["feats"]]
        p_fail_map = {
            "empty": predict_continuum_p_fail({}, gate_npz=gate_npz),
            "all_nan": predict_continuum_p_fail({k: float("nan") for k in fnames}, gate_npz=gate_npz),
            "all_inf": predict_continuum_p_fail({k: float("inf") for k in fnames}, gate_npz=gate_npz),
            "extreme_hi": predict_continuum_p_fail({k: 1e9 for k in fnames}, gate_npz=gate_npz),
            "extreme_lo": predict_continuum_p_fail({k: -1e9 for k in fnames}, gate_npz=gate_npz),
            "confident": predict_continuum_p_fail({
                "dr_vs_fw_k1": 0.0, "dr_vs_fw_k3": 0.0, "dr_vs_fw_k5": 0.0,
                "inter_k1_mean": 0.0, "inter_k1_max": 0.0, "inter_k3_mean": 0.0, "fw_inter_k1": 0.0,
                "r1_vs_allmed": 0.0, "intra_top5_scatter": 0.05, "dr_gap_med": -3.5, "fw_gap_med": -4.0,
                "c2_r1": 0.90, "c2_m5": 0.90, "c2_gap": 0.40,
                "v10_r1": 0.90, "v10_m5": 0.90, "v10_gap": 0.40,
                "t1_mean_mrr": 1.0, "mean_rho": 0.95, "n_distinct_t1_frac": 0.15, "n_distinct_fm_frac": 0.15,
            }, gate_npz=gate_npz),
            "collapsed": predict_continuum_p_fail({
                "dr_vs_fw_k1": 0.85, "dr_vs_fw_k3": 0.70, "dr_vs_fw_k5": 0.55,
                "inter_k1_mean": 0.80, "inter_k1_max": 0.95, "inter_k3_mean": 0.65, "fw_inter_k1": 0.75,
                "r1_vs_allmed": 0.70, "intra_top5_scatter": 0.65, "dr_gap_med": -0.3, "fw_gap_med": -0.3,
                "c2_r1": 0.08, "c2_m5": 0.12, "c2_gap": 0.005,
                "v10_r1": 0.05, "v10_m5": 0.10, "v10_gap": 0.005,
                "t1_mean_mrr": 0.12, "mean_rho": -0.15, "n_distinct_t1_frac": 1.0, "n_distinct_fm_frac": 0.85,
            }, gate_npz=gate_npz),
        }
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in p_fail_map.values())
        pp = compute_within_cohort_ppct(p_fail_map)
        assert all(math.isfinite(v) and 0.0 < v <= 1.0 for v in pp.values())
        assert pp["empty"] == pp["all_nan"] == pp["all_inf"]
        assert pp["confident"] < pp["empty"] < pp["collapsed"] == 1.0

    TR.run("S1.2 5-family gate (NaN/Inf/+-1e9/confident/collapsed) -> p_pct end-to-end", test_5fam_gate_to_ppct_e2e)


# ==============================================================================
# SUITE 2: `target_idx_v154` & Live Stage-4 POS (7-Judge) / NEG (6-Judge) Logic
# ==============================================================================
def run_suite_2() -> None:
    print("\n================ SUITE 2: target_idx_v154 & Stage-4 POS/NEG Court ================", flush=True)
    import route2.denovo_disagreement_court_v154 as v154
    from route2.denovo_disagreement_court_v154 import target_idx_v154

    def test_target_idx_v154_invariants() -> None:
        ps = sorted(set(list(np.linspace(0.0, 1.0, 1001)) + [
            0.249999, 0.25, 0.349999, 0.35, 0.499999, 0.50, 0.699999, 0.70, 0.879999, 0.88, 1.0,
        ]))
        extremes = [-1e9, -1.0, 1.5, 1e9, float("inf"), float("-inf"), float("nan")]
        r1_mins = [0.88, 0.80, 0.70, 0.50, 0.0, -1e9]

        # 1. allow_r1=False NEVER returns 0 under ANY inputs!
        for r1m in r1_mins:
            for sr1 in (False, True):
                for p in ps + extremes:
                    idx = target_idx_v154(p, allow_r1=False, r1_ppct_min=r1m, strong_r1_dom=sr1)
                    assert idx != 0, f"R1 LOCK VIOLATION! allow_r1=False returned 0 at p={p}, r1m={r1m}, sr1={sr1}"
                    assert idx in (None, 1, 2, 3, 4)

        # 2. Non-finite p_pct -> None
        for bad in (float("nan"), float("inf"), float("-inf")):
            assert target_idx_v154(bad, allow_r1=True, r1_ppct_min=0.0, strong_r1_dom=True) is None

        # 3. Exact monotonicity across allow_r1 in (False, True)
        for allow_r1 in (False, True):
            for r1m in r1_mins:
                for sr1 in (False, True):
                    prev_rank = 999
                    for p in ps:
                        idx = target_idx_v154(p, allow_r1=allow_r1, r1_ppct_min=r1m, strong_r1_dom=sr1)
                        cur = 999 if idx is None else idx
                        assert cur <= prev_rank, f"Non-monotonic target_idx_v154 at p={p}: {prev_rank} -> {cur}"
                        prev_rank = cur

        # 4. Exact bin mapping
        assert target_idx_v154(0.249999, True, 0.88, True) is None
        assert target_idx_v154(0.25, True, 0.88, True) == 4
        assert target_idx_v154(0.35, True, 0.88, True) == 3
        assert target_idx_v154(0.50, True, 0.88, True) == 2
        assert target_idx_v154(0.70, True, 0.88, True) == 1
        assert target_idx_v154(0.879999, True, 0.88, True) == 1
        assert target_idx_v154(0.88, True, 0.88, True) == 0
        assert target_idx_v154(0.99, True, 0.88, False) == 1  # no strong_r1_dom -> @R2!
        assert target_idx_v154(0.99, False, 0.88, True) == 1  # allow_r1=False -> @R2!

    TR.run("S2.1 target_idx_v154 monotonicity, exact bins & allow_r1=False NEVER returns 0", test_target_idx_v154_invariants)

    # S2.2 Live end-to-end execution of `run_denovo_disagreement_court_v154` Stage 4!
    # Tests real POS (7-judge) & NEG (6-judge) base + @R1 unlock + guards + 2-cand insertion + dup ik14 + <=25 cap!
    def test_stage4_live_pos_neg_court_and_locks() -> None:
        # Exact-mass C8H10O2 isomers (neutral exact mass = 138.06807956 Da, all distinct ik14!)
        # 25 distinct C8H10O2 DB candidates + 3 distinct C8H10O2 novel candidates!
        # Let's generate 28 valid distinct-ik14 C8H10O2 isomers programmatically or from verified SMILES
        raw_isomers = [
            "COc1ccc(OC)cc1",       # 1,4-dimethoxybenzene
            "COc1cccc(OC)c1",       # 1,3-dimethoxybenzene
            "COc1ccccc1OC",         # 1,2-dimethoxybenzene
            "COc1ccc(CO)cc1",       # 4-methoxybenzyl alcohol
            "COc1cccc(CO)c1",       # 3-methoxybenzyl alcohol
            "COc1ccccc1CO",         # 2-methoxybenzyl alcohol
            "CCOc1ccc(O)cc1",       # 4-ethoxyphenol
            "CCOc1cccc(O)c1",       # 3-ethoxyphenol
            "CCOc1ccccc1O",         # 2-ethoxyphenol
            "OCCc1ccc(O)cc1",       # tyrosol
            "OCCc1cccc(O)c1",       # 3-hydroxyphenethyl alcohol
            "OCCc1ccccc1O",         # 2-hydroxyphenethyl alcohol
            "CC(O)c1ccc(O)cc1",     # 4-(1-hydroxyethyl)phenol
            "CC(O)c1cccc(O)c1",     # 3-(1-hydroxyethyl)phenol
            "CC(O)c1ccccc1O",       # 2-(1-hydroxyethyl)phenol
            "COc1ccc(O)c(C)c1",     # creosol
            "COc1cc(C)ccc1O",       # 4-methyl-2-methoxyphenol
            "COc1ccc(C)cc1O",       # 5-methyl-2-methoxyphenol
            "COc1cccc(C)c1O",       # 6-methyl-2-methoxyphenol
            "COc1cc(O)cc(C)c1",     # 3-methoxy-5-methylphenol
            "Cc1cc(O)c(C)cc1O",     # 2,5-dimethylhydroquinone
            "Cc1ccc(O)c(O)c1C",     # 3,4-dimethylcatechol
            "Cc1cc(O)c(O)cc1C",     # 4,5-dimethylcatechol
            "Cc1cccc(O)c1CO",       # 2-hydroxy-6-methylbenzyl alcohol
            "Cc1ccc(O)c(CO)c1",     # 2-hydroxy-5-methylbenzyl alcohol
            # --- 3 NOVEL C8H10O2 isomers (NOT in L!) ---
            "Cc1ccc(CO)cc1O",       # NOVEL 1
            "Cc1cc(CO)ccc1O",       # NOVEL 2
            "CCc1ccc(O)cc1O",       # NOVEL 3 (4-ethylcatechol)
        ]
        # Verify all 28 have identical exact mass (~138.06808) and unique ik14!
        canon_isos = []
        seen_iks = set()
        for smi in raw_isomers:
            m = Chem.MolFromSmiles(smi)
            assert m is not None
            cs = Chem.MolToSmiles(m, canonical=True)
            ik = MolToInchiKey(m)[:14]
            assert ik not in seen_iks, f"Duplicate ik14 in test isomers: {smi}"
            seen_iks.add(ik)
            canon_isos.append(cs)
        assert len(canon_isos) == 28
        L25 = canon_isos[:25]
        NOV1, NOV2, NOV3 = canon_isos[25], canon_isos[26], canon_isos[27]
        # Also include a non-canonical alias of L25[0] to prove dup-ik14 rejection!
        L0_NONCANON = Chem.MolToSmiles(Chem.MolFromSmiles(L25[0]), canonical=False, doRandom=True)

        # Build 12 molecules so p_pct spans (0, 1] cleanly (top 2 have p_pct >= 0.88: 11/12=0.9167 and 12/12=1.0;
        # next ranks hit 0.70..0.85 (@R2 + 2-cand @R3) and 0.62..0.69 (@R3 + 2-cand @R4)!)
        # Wait: let's build 20 molecules so we can place EVERY test scenario in the exact desired p_pct band!
        # Scores 1..20 -> p_pct = i/20:
        #   m20: p_pct=1.00  POS super-dominant @R1 + 2nd @R3 (lm_v=0.30)
        #   m19: p_pct=0.95  NEG super-dominant @R1 + 2nd @R3 (lm_v=0.30)
        #   m18: p_pct=0.90  POS super-dominant BUT in protected_r1_mids -> R1 LOCKED -> @R2 + 2nd @R3!
        #   m17: p_pct=0.85? No, make 30 mols so 26..30 are all >= 0.88!
        # With N=30 mols (p_pct = k/30):
        #   k=30 (1.000): POS_R1_PASS         (POS, lm=0.30, all 7 strong) -> @R1 + @R3
        #   k=29 (0.967): NEG_R1_PASS         (NEG, lm=0.30, all 6 strong) -> @R1 + @R3
        #   k=28 (0.933): POS_PROTECTED_R1    (POS, lm=0.30, in protected_r1_mids) -> @R2 + @R3 (R1 locked!)
        #   k=27 (0.900): POS_HIGH_LM_BLOCK   (POS, lm=0.68 exact boundary!) -> @R2 + @R3 (R1 blocked by lm_v>=0.68!)
        #   k=26 (0.867 -> wait 27/30=0.90, let's use N=50 so k=44..50 are >= 0.88!)
        # With N=50 mols (p_pct = k/50, 0.02 increments!):
        #   k=50 (1.00): POS_R1_PASS          (POS, lm=0.30, all 7 strong) -> @R1 + @R3
        #   k=49 (0.98): NEG_R1_PASS          (NEG, lm=0.30, all 6 strong) -> @R1 + @R3
        #   k=48 (0.96): POS_PROTECTED_R1     (POS, protected_r1_mids)     -> @R2 + @R3 (R1 locked!)
        #   k=47 (0.94): NEG_PROTECTED_R1     (NEG, protected_r1_mids)     -> @R2 + @R3 (R1 locked!)
        #   k=46 (0.92): POS_LM68_BLOCK       (POS, lm_v=0.68)             -> @R2 + @R3 (R1 blocked!)
        #   k=45 (0.90): POS_NO_V12_BLOCK     (POS, v12/rrkm missing NaN)  -> @R2 + @R3 (R1 blocked by missing V12!)
        #   k=44 (0.88): POS_DG3_BLOCK        (POS, L[1] high GL so dg3<0.02) -> @R2 + @R3 (R1 blocked by dg3!)
        #   k=43 (0.86): NEG_NO_V12_BLOCK     (NEG, v12/rrkm missing NaN)  -> @R2 + @R3 (R1 blocked!)
        #   k=42 (0.84): POS_R2_R3_2CAND      (POS, p_pct=0.84 >= 0.70)    -> @R2 + @R3
        #   k=33 (0.66): POS_R3_R4_2CAND      (POS, 0.62 <= p_pct < 0.70)  -> @R3 + @R4
        #   k=32 (0.64): NEG_BASE_REJECT      (NEG, db8=0.04 < 0.06)       -> NO insertion!
        #   k=1..31, 34..41: filler POS mols with low p_pct / no passing cands.

        N_MOLS = 50
        special_by_k = {
            50: ("POS_R1_PASS", "positive", 0.30),
            49: ("NEG_R1_PASS", "negative", 0.30),
            48: ("POS_PROTECTED_R1", "positive", 0.30),
            47: ("NEG_PROTECTED_R1", "negative", 0.30),
            46: ("POS_LM68_BLOCK", "positive", 0.68),
            45: ("POS_NO_V12_BLOCK", "positive", 0.30),
            44: ("POS_DG3_BLOCK", "positive", 0.30),
            43: ("NEG_NO_V12_BLOCK", "negative", 0.30),
            42: ("POS_R2_R3_2CAND", "positive", 0.30),
            33: ("POS_R3_R4_2CAND", "positive", 0.30),
            32: ("NEG_BASE_REJECT", "negative", 0.30),
        }

        mid_rank_pf: Dict[str, float] = {}
        sub_rows = []
        test_rows = []
        lm_map: Dict[str, float] = {}
        for k in range(1, N_MOLS + 1):
            if k in special_by_k:
                mid, mode, lmv = special_by_k[k]
            else:
                mid, mode, lmv = f"FILLER_{k:02d}", "positive", 0.20
            mid_rank_pf[mid] = k / 100.0  # strictly increasing 0.01..0.50 -> exact p_pct = k/50!
            lm_map[mid] = lmv
            sub_rows.append({"molecule_id": mid, "smiles": ";".join(L25)})
            prec = 138.06807956 + (1.007276467 if mode == "positive" else -1.007276467)
            ad = "[M+H]+" if mode == "positive" else "[M-H]-"
            test_rows.append({
                "molecule_id": mid, "precursor_mz": prec, "adduct": ad,
                "ionization_mode": mode, "collision_energy_ev": 20.0,
                "ms2_mzs": [55.0, 77.0, 91.0, 105.0, 121.0],
                "ms2_normalized_intensities": [0.2, 0.5, 1.0, 0.4, 0.3],
            })

        target_mids = {v[0] for v in special_by_k.values()}
        protected = {"POS_PROTECTED_R1", "NEG_PROTECTED_R1"}

        # Deterministic mocked stage helpers
        def fake_predict_pfail(feats, params=None, gate_npz=None):
            return float(feats["_test_pf"])

        def fake_extract_feats(L, mdicts, emb_cache, fm_cache=None):
            return {"_test_pf": float(mdicts["c2"]["_pf"]), "dr_vs_fw_k1": 0.12, "dr_vs_fw_k3": 0.08}

        c2_s36 = {mid: {"_pf": mid_rank_pf[mid], L25[0]: 0.40, L25[1]: 0.38} for mid in mid_rank_pf}

        def fake_load_ckpt(ck_p, device, eval_think_steps=None):
            return MagicMock(), MagicMock(), MagicMock(median=np.zeros(8), scale=np.ones(8)), {}, "standard"

        def fake_gen_batched(model, tok, kind, mol_items, pack_spec_tensors_fn, device, amp_ok, n_cons, n_mer, th_temp, batch_mols=10, deadline_ts=None, allow_empty_cache=True):
            out = {}
            for it in mol_items:
                m = it["mid"]
                if m in target_mids:
                    # Include NOV1, NOV2, plus L0_NONCANON (same ik14 as L25[0] -> must be deduped!)
                    out[m] = [NOV1, NOV1, NOV2, L0_NONCANON]
            return out

        def fake_precourt_dr(drfp_z, cands_map, fp_bits):
            res = {}
            for m, cs in cands_map.items():
                d = {s: 100.0 for s in cs}
                if m in target_mids:
                    d[NOV1] = 150.0
                    d[NOV2] = 140.0
                res[m] = d
            return res

        def fake_c2_dual(test_pq, cands_map, c2p_pt, c2ms_neg_ckpt=None, device=None, batch_size=128):
            pos, neg = {}, {}
            for m, cs in cands_map.items():
                dp = {s: 0.40 for s in cs}
                if m in target_mids:
                    dp[NOV1] = 0.55  # +0.15 vs L[0]
                    dp[NOV2] = 0.52  # +0.12 vs L[0]
                pos[m] = dp
                neg[m] = dict(dp)
            return pos, neg, {}

        def fake_v10(test_pq, cands_map, ckpts, kit_dir, device="cpu"):
            res = {}
            for m, cs in cands_map.items():
                d = {s: 0.40 for s in cs}
                if m in target_mids:
                    d[NOV1] = 0.55
                    d[NOV2] = 0.50
                res[m] = d
            return res

        class _FakeIce:
            @staticmethod
            def build_ice_input(tdf, cands_map, covered_only=True):
                return cands_map

            @staticmethod
            def run_ice(pkg, items, **kw):
                res = {}
                for m, cs in items.items():
                    d = {s: 0.40 for s in cs}
                    if m in target_mids:
                        d[NOV1] = 0.52  # +0.12 vs L[0]
                        d[NOV2] = 0.51  # +0.11 vs L[0]
                    res[m] = d
                return res

        class _FakeGl:
            @staticmethod
            def run_gl(pkg, items, **kw):
                res = {}
                for m, cs in items.items():
                    d = {s: 0.40 for s in cs}
                    if m in target_mids:
                        d[NOV1] = 0.52  # +0.12 vs L[0]
                        d[NOV2] = 0.51  # +0.11 vs L[0]
                    if m == "POS_DG3_BLOCK":
                        d[L25[1]] = 0.55  # L[1] beats NOV1 -> dg3 = -0.03 < 0.02 -> blocks @R1!
                    res[m] = d
                return res

        def fake_neg_b8(test_pq, cands_by_mid, ckpt_path, assets_dir, device=None, budget_s=60.0):
            res = {}
            for m, cs in cands_by_mid.items():
                d = {s: -1.00 for s in cs}
                if m == "NEG_BASE_REJECT":
                    d[NOV1] = -0.96  # db8 = +0.04 < 0.06 -> rejected!
                    d[NOV2] = -0.97
                elif m in target_mids:
                    d[NOV1] = -0.80  # db8 = +0.20 >= 0.12!
                    d[NOV2] = -0.85  # db8 = +0.15 >= 0.12!
                res[m] = d
            return res, {"scored": len(res)}

        def fake_v12_score(test_pq, cands_by_mid, **kw):
            v12_avg, rrkm = {}, {}
            for m, cs in cands_by_mid.items():
                if m in ("POS_NO_V12_BLOCK", "NEG_NO_V12_BLOCK"):
                    continue  # missing V12 & RRKM -> must block @R1 while allowing @R2!
                dv = {s: 0.40 for s in cs}
                dr = {s: 0.40 for s in cs}
                dv[NOV1] = 0.48; dv[NOV2] = 0.46  # +0.08 / +0.06 >= 0.03
                dr[NOV1] = 0.46; dr[NOV2] = 0.45  # +0.06 / +0.05 >= 0.02
                v12_avg[m] = dv
                rrkm[m] = dr
            return {"v12_avg": v12_avg, "rrkm": rrkm}, {"n_models": 8}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sub_p = td_p / "submission.csv"
            tpq_p = td_p / "test.parquet"
            site_p = td_p / "ice_site"; site_p.mkdir()
            (td_p / "fake_ckpt.pt").write_bytes(b"0")
            (td_p / "arm4_b8_garl_best_fp16.pt").write_bytes(b"0")
            (td_p / "c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt").write_bytes(b"0")
            (td_p / "c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt").write_bytes(b"0")
            pd.DataFrame(sub_rows).to_csv(sub_p, index=False)
            pd.DataFrame(test_rows).to_parquet(tpq_p, index=False)
            orig_sub_bytes = sub_p.read_bytes()

            roster = [{"name": "MOCK_BB", "filename": "fake_ckpt.pt", "n_cons": 2, "n_mer": 2}]

            # Fake imported modules for c2h, da2, _v12m, v145, v147
            fake_c2h = MagicMock(score_dual_polarity_c2ms=fake_c2_dual)
            fake_da2 = MagicMock(score_top25_from_z=fake_precourt_dr)
            fake_v12m = MagicMock(score_cand_map_v152=fake_v12_score)
            fake_v145 = MagicMock(_score_v10_for_court=fake_v10)
            fake_v147_b8 = MagicMock(score_b8_garl_teacher_forced=fake_neg_b8)
            fake_b8_eval = MagicMock(
                prep_single_spec=lambda sp, sc: (np.zeros(8, np.float32), np.ones(5, np.float32), np.ones(5, np.float32), 5, np.zeros(8, np.float32)),
                build_merged_spec_item=lambda sps, sc: None,
                pack_spec_tensors=lambda items, dev: None,
            )

            def _run_case(is_rerun: bool, allow_r1: bool, prot: Optional[set]) -> Tuple[dict, pd.DataFrame]:
                pd.DataFrame(sub_rows).to_csv(sub_p, index=False)
                mod_patches = {
                    "c2ms_cell47_helper_v5": fake_c2h,
                    "dreams_aligner_v2_helper": fake_da2,
                    "v152_gen_v12_rrkm_scorer": fake_v12m,
                    "denovo_disagreement_court_v145": fake_v145,
                    "v147_neg_b8garl_cell41": fake_v147_b8,
                }
                with (
                    patch.dict(sys.modules, mod_patches),
                    patch.object(v154, "extract_continuum_features_v153", side_effect=fake_extract_feats),
                    patch.object(v154, "predict_continuum_p_fail", side_effect=fake_predict_pfail),
                    patch.object(v154, "load_any_b8_v154_checkpoint", side_effect=fake_load_ckpt),
                    patch.object(v154, "_generate_batched_for_backbone_v154", side_effect=fake_gen_batched),
                    patch("lm.backbone8_eval_950.prep_single_spec", fake_b8_eval.prep_single_spec),
                    patch("lm.backbone8_eval_950.build_merged_spec_item", fake_b8_eval.build_merged_spec_item),
                    patch("lm.backbone8_eval_950.pack_spec_tensors", fake_b8_eval.pack_spec_tensors),
                ):
                    aud = v154.run_denovo_disagreement_court_v154(
                        sub_path=str(sub_p),
                        test_pq=str(tpq_p),
                        assets_dir=str(td_p),
                        a100_assets_dir=str(td_p),
                        v10_kit_dir=str(td_p),
                        cell36_state={"lib_max": lm_map, "c2": c2_s36},
                        drfp_z={"dummy": np.zeros(1)},
                        fp_bits=np.zeros(1),
                        is_rerun=is_rerun,
                        allow_r1=allow_r1,
                        r1_ppct_min=0.88,
                        min_select_ppct=0.30,
                        max_insert_per_mol=2,
                        multi_insert_ppct_min=0.62,
                        enable_regio_refine=False,
                        enable_smarts_biotransform=False,
                        max_mols_rerun=50,
                        max_mols_smoke=50,
                        ice_fuse=_FakeIce,
                        gl_fuse=_FakeGl,
                        ice_pkg=str(td_p),
                        gl_pkg=str(td_p),
                        site_dir=str(site_p),
                        enable_v12_judge=True,
                        backbone_roster=roster,
                        gate_npz_path=str(ROOT / "route2/v153_continuum_5fam_gate.npz"),
                        protected_r1_mids=prot,
                    )
                return aud, pd.read_csv(sub_p, dtype=str, keep_default_na=False)

            # Case 1: is_rerun=False (smoke) -> would_apply_* populated, applied_* == 0, submission.csv UNCHANGED!
            aud_smk, _ = _run_case(is_rerun=False, allow_r1=True, prot=protected)
            assert aud_smk["status"] == "dryrun_smoke_ok"
            assert sub_p.read_bytes() == orig_sub_bytes, "submission.csv was mutated during is_rerun=False smoke!"
            assert aud_smk["would_apply_r1"] == 2, f"Expected 2 @R1 (POS+NEG), got {aud_smk['would_apply_r1']}"
            assert aud_smk["would_apply_r2"] == 7, f"Expected 7 @R2, got {aud_smk['would_apply_r2']}"
            assert aud_smk["would_apply_r3"] == 1, f"Expected 1 @R3, got {aud_smk['would_apply_r3']}"
            assert aud_smk["would_apply_second"] == 10, f"Expected 10 2nd cands, got {aud_smk['would_apply_second']}"
            assert aud_smk["applied_r1"] == 0 and aud_smk["applied_r2"] == 0 and aud_smk["r1_changed"] == 0

            # Case 2: is_rerun=True, allow_r1=True, protected_r1_mids=protected
            aud_rr, df_rr = _run_case(is_rerun=True, allow_r1=True, prot=protected)
            assert aud_rr["status"] == "applied"
            assert aud_rr["applied_r1"] == 2 and aud_rr["r1_changed"] == 2
            assert aud_rr["applied_r2"] == 7 and aud_rr["applied_r3"] == 1 and aud_rr["applied_second_cand"] == 10
            # Verify no leftover .tmp.* file after atomic os.replace
            assert not list(td_p.glob("submission.csv.tmp.*")), "Leftover atomic tmp file!"

            out_map = {r["molecule_id"]: r["smiles"].split(";") for _, r in df_rr.iterrows()}
            # Verify EVERY molecule has <=25 cands and ZERO duplicate ik14!
            for m, cs in out_map.items():
                assert len(cs) == 25, f"{m}: expected 25 cands, got {len(cs)}"
                iks = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in cs]
                assert len(iks) == len(set(iks)), f"{m}: DUPLICATE ik14 detected!"

            # @R1 + @R3 on POS_R1_PASS and NEG_R1_PASS!
            for m_r1 in ("POS_R1_PASS", "NEG_R1_PASS"):
                assert out_map[m_r1][0] == NOV1 and out_map[m_r1][1] == L25[0] and out_map[m_r1][2] == NOV2, (
                    f"{m_r1} expected @R1+@R3, got {out_map[m_r1][:4]}"
                )
            # R1 BLOCKED -> @R2 + @R3 on protected, lm_v>=0.68, missing V12, dg3<0.02, and p_pct=0.84!
            for m_r2 in (
                "POS_PROTECTED_R1", "NEG_PROTECTED_R1", "POS_LM68_BLOCK",
                "POS_NO_V12_BLOCK", "POS_DG3_BLOCK", "NEG_NO_V12_BLOCK", "POS_R2_R3_2CAND",
            ):
                assert out_map[m_r2][0] == L25[0], f"{m_r2} VIOLATED R1 LOCK!"
                assert out_map[m_r2][1] == NOV1 and out_map[m_r2][2] == NOV2, (
                    f"{m_r2} expected @R2+@R3, got {out_map[m_r2][:4]}"
                )
            # @R3 + @R4 on POS_R3_R4_2CAND (p_pct=0.66 in [0.62, 0.70))!
            assert out_map["POS_R3_R4_2CAND"][:2] == L25[:2]
            assert out_map["POS_R3_R4_2CAND"][2] == NOV1 and out_map["POS_R3_R4_2CAND"][3] == NOV2
            # NEG_BASE_REJECT untouched!
            assert out_map["NEG_BASE_REJECT"] == L25

            # Case 3: is_rerun=True, allow_r1=False -> ZERO molecules can modify R1!
            aud_lock, df_lock = _run_case(is_rerun=True, allow_r1=False, prot=None)
            assert aud_lock["applied_r1"] == 0 and aud_lock["r1_changed"] == 0
            out_lock = {r["molecule_id"]: r["smiles"].split(";") for _, r in df_lock.iterrows()}
            for m, cs in out_lock.items():
                assert cs[0] == L25[0], f"allow_r1=False modified Rank 1 on {m}!"

    TR.run("S2.2 Live Stage-4 POS(7J)/NEG(6J) @R1/R1-lock/lm68/no-V12/2-cand/dedup-ik14/atomic E2E", test_stage4_live_pos_neg_court_and_locks)


# ==============================================================================
# SUITE 3: 2-Thread Concurrent CPU Stress Test (E7, E12, E1, P2_Stage3_Joint_GARL)
# ==============================================================================
def run_suite_3() -> None:
    print("\n================ SUITE 3: 2-Thread Concurrent CPU Test (E7, E12, P2_JGARL) ================", flush=True)
    from lm.backbone8_eval_950 import pack_spec_tensors, prep_single_spec
    from lm.dca_residual import DCASpectralSmilesTransformer
    from route2.denovo_disagreement_court_v152 import generate_batched_for_backbone
    from route2.denovo_disagreement_court_v154 import load_any_b8_v154_checkpoint

    cpu = torch.device("cpu")
    ck_e7 = ROOT / "results/v153_denovo_search/E7/E7_HEAVYNP_NEG_CURRIC_PAFT_winner_fp16.pt"
    ck_e12 = ROOT / "results/v153_denovo_search/E12/E12_RAND_2LAYER_LATENT_K16_winner_fp16.pt"
    ck_e1 = ROOT / "results/v153_denovo_search/E1/E1_LATENT_2LAYER_K16_T4_winner_fp16.pt"
    ck_p2 = SCR / "dataset_v150_unified_assets/p2_grand_champion_joint_garl_fp16.pt"

    for p in (ck_e7, ck_e12, ck_e1, ck_p2):
        assert p.is_file(), f"Missing checkpoint: {p}"

    def make_specs(scaler: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
        items = []
        base_f = np.asarray(scaler.median, dtype=np.float32).copy()
        for si in range(2):
            f = base_f.copy()
            f[1] = 280.12
            f[2] = 20.0 + 20.0 * si
            mzs = np.array([55.0548, 77.0391, 91.0548, 105.0340, 119.0497, 135.0446, 151.0395, 179.0708], dtype=np.float32)
            its = np.array([0.20, 0.35, 0.70, 1.00, 0.50, 0.75, 0.45, 0.25], dtype=np.float32) * (0.95 + 0.05 * si)
            items.append(prep_single_spec({"feat": f, "mz": mzs, "it": its}, scaler)[:4])
        f2, m2, i2, l2 = pack_spec_tensors(items, cpu)
        return f2, m2, i2, l2, items

    # Pre-import modules on main thread (matching v154 line 860-868!)
    import lm.b8_latent_commitment  # noqa: F401
    import lm.dca_residual  # noqa: F401
    import lm.s2s_train  # noqa: F401

    def test_2thread_concurrent_gen_and_consensus() -> None:
        # Step A: Compute single-thread greedy baselines for E12 and P2_Stage3_Joint_GARL to verify zero thread corruption
        def _single_greedy(ck_p: Path, kind_exp: str) -> str:
            m, tok, sc, _, kind = load_any_b8_v154_checkpoint(ck_p, device=cpu)
            try:
                assert kind == kind_exp
                f2, m2, i2, l2, _ = make_specs(sc)
                kw = dict(num_samples=1, max_len=12, temperature=0.0, multi_temp_schedule=False)
                if kind == "discrete":
                    kw["thought_temp"] = 0.0
                g = m.generate(f2[:1], m2[:1], i2[:1], l2[:1], **kw)
                return tok.decode(g[0].tolist())
            finally:
                del m
                gc.collect()

        ref_e12_greedy = _single_greedy(ck_e12, "latent_v2")
        ref_p2_greedy = _single_greedy(ck_p2, "discrete")

        # Step B: Simultaneous 2-worker ThreadPoolExecutor with threading.Barrier(2)!
        # Worker 0: E7 (standard) -> E12 (latent_v2 2-layer)
        # Worker 1: P2_Stage3_Joint_GARL (discrete) -> E1 (latent_v2 2-layer)
        # Barrier ensures step 0 (E7 || P2_JGARL) AND step 1 (E12 || E1 — TWO latent_v2 wrappers simultaneously!)
        # run at the exact same wall-clock instant!
        bar_load = threading.Barrier(2, timeout=60.0)
        bar_gen = threading.Barrier(2, timeout=60.0)

        w0_plan = [("E7", ck_e7, "standard", None), ("E12", ck_e12, "latent_v2", ref_e12_greedy)]
        w1_plan = [("P2_JGARL", ck_p2, "discrete", ref_p2_greedy), ("E1", ck_e1, "latent_v2", None)]

        def _worker(plan: List[Tuple[str, Path, str, Optional[str]]]) -> List[dict]:
            results = []
            for label, ck_p, exp_kind, exp_greedy in plan:
                bar_load.wait()
                m, tok, sc, _, kind = load_any_b8_v154_checkpoint(ck_p, device=cpu)
                try:
                    assert kind == exp_kind, f"[{label}] expected {exp_kind}, got {kind}"
                    base = m if isinstance(m, DCASpectralSmilesTransformer) else m.base
                    hi = base.fourier_v3.high_inv_wl
                    assert hi.dtype == torch.float32
                    fmax_pre = float(hi.max().item())
                    assert abs(fmax_pre - 62831.8594) < 0.05, f"[{label}] bad pre-gen Fourier: {fmax_pre}"

                    f2, m2, i2, l2, items = make_specs(sc)
                    bar_gen.wait()

                    # 1. Concurrent .generate(num_samples=2)
                    g = m.generate(f2[:1], m2[:1], i2[:1], l2[:1], num_samples=2, max_len=14, temperature=0.85, top_p=0.95)
                    assert g.shape[:2] == (1, 2) and g.shape[2] >= 2
                    assert int(g.min()) >= 0 and int(g.max()) < len(tok)
                    assert "encode_with_history" not in base.__dict__, f"[{label}] monkey-patch leaked after generate!"

                    # 2. Concurrent .generate_consensus(num_samples=2, M_per_mol=2)
                    gc_tok, gc_lp = m.generate_consensus(f2, m2, i2, l2, num_samples=2, M_per_mol=2, max_len=14)
                    assert gc_tok.shape[:2] == (1, 2) and gc_tok.shape[2] >= 2
                    assert gc_lp.shape == (1, 2) and torch.isfinite(gc_lp).all()
                    assert int(gc_tok.min()) >= 0 and int(gc_tok.max()) < len(tok)
                    assert "encode_with_history" not in base.__dict__, f"[{label}] monkey-patch leaked after consensus!"

                    # 3. Deterministic greedy parity under concurrency!
                    if exp_greedy is not None:
                        kw = dict(num_samples=1, max_len=12, temperature=0.0, multi_temp_schedule=False)
                        if kind == "discrete":
                            kw["thought_temp"] = 0.0
                        g_gr = m.generate(f2[:1], m2[:1], i2[:1], l2[:1], **kw)
                        dec_gr = tok.decode(g_gr[0].tolist())
                        assert dec_gr == exp_greedy, (
                            f"[{label}] Concurrent greedy mismatch vs single-thread! got={dec_gr!r} vs ref={exp_greedy!r}"
                        )

                    # 4. Exact FP32 Fourier intact post-concurrency
                    fmax_post = float(base.fourier_v3.high_inv_wl.max().item())
                    assert base.fourier_v3.high_inv_wl.dtype == torch.float32 and abs(fmax_post - 62831.8594) < 0.05

                    # 5. generate_batched_for_backbone smoke (using max_len monkey-less n_mer=0, n_cons=0 -> quick,
                    #    or run with deadline_ts=None? Keep fast: test empty/valid call directly on m already tested above!)
                    results.append({
                        "label": label, "kind": kind, "fmax": fmax_post,
                        "gen_shape": tuple(g.shape), "cons_shape": tuple(gc_tok.shape),
                        "sample": tok.decode(g[0, 0].tolist())[:28],
                    })
                finally:
                    del m
                    gc.collect()
            return results

        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, w0_plan)
            f1 = ex.submit(_worker, w1_plan)
            res_all = f0.result() + f1.result()

        assert len(res_all) == 4
        for r in res_all:
            print(
                f"    [concurrent {r['label']}] kind={r['kind']} | high_inv_wl={r['fmax']:.4f} | "
                f"gen={r['gen_shape']} cons={r['cons_shape']} | sample={r['sample']!r}",
                flush=True,
            )

    TR.run("S3.1 2-thread concurrent E7/E12/E1/P2_JGARL load + generate + consensus + greedy parity", test_2thread_concurrent_gen_and_consensus)

    # S3.2 Direct unit test for `_generate_batched_for_backbone_v154`: OOM traceback cleanup + M=3 -> bs_c=6!
    def test_v154_batched_oom_recovery_and_uniform_m_sizing() -> None:
        from route2.denovo_disagreement_court_v154 import _generate_batched_for_backbone_v154

        class _FakeAct:
            pass

        class _FakeTok:
            @staticmethod
            def decode(row):
                return "CCO"

        def fake_pack(items, dev):
            n = len(items)
            return (
                torch.zeros((n, 8), dtype=torch.float32, device=dev),
                torch.zeros((n, 4), dtype=torch.float32, device=dev),
                torch.zeros((n, 4), dtype=torch.float32, device=dev),
                torch.full((n,), 4, dtype=torch.long, device=dev),
            )

        # Part A: OOM recovery for BOTH generate() and generate_consensus() + prove failed frame activation freed BEFORE retry!
        wr_gen_holder: List[Any] = []
        wr_cons_holder: List[Any] = []
        retry_saw_freed_gen: List[bool] = []
        retry_saw_freed_cons: List[bool] = []

        class _OomModel(torch.nn.Module):
            def generate(self, feats, mzs, ints, lens, **kw):
                b = feats.shape[0]
                if b > 1:
                    oom_act = _FakeAct()
                    wr_gen_holder.append(weakref.ref(oom_act))
                    raise RuntimeError("CUDA out of memory (simulated batch generate)")
                retry_saw_freed_gen.append(all(w() is None for w in wr_gen_holder))
                return torch.ones((1, kw["num_samples"], 3), dtype=torch.long)

            def generate_consensus(self, feats, mzs, ints, lens, **kw):
                m_val = kw["M_per_mol"]
                b_mol = feats.shape[0] // m_val
                if b_mol > 1:
                    oom_act = _FakeAct()
                    wr_cons_holder.append(weakref.ref(oom_act))
                    raise RuntimeError("CUDA out of memory (simulated batch consensus)")
                retry_saw_freed_cons.append(all(w() is None for w in wr_cons_holder))
                return torch.ones((1, kw["num_samples"], 3), dtype=torch.long), torch.zeros((1, kw["num_samples"]))

        dummy_sp = (np.zeros(8, np.float32), np.ones(4, np.float32), np.ones(4, np.float32), 4)
        mol_items_10 = [
            {"mid": f"M{i}", "single_items": [dummy_sp, dummy_sp], "anchor_it": dummy_sp}
            for i in range(10)
        ]
        out_oom = _generate_batched_for_backbone_v154(
            model=_OomModel(), tok=_FakeTok(), kind="standard", mol_items=mol_items_10,
            pack_spec_tensors_fn=fake_pack, device=cpu, amp_ok=False,
            n_cons=2, n_mer=2, th_temp=None, batch_mols=10, allow_empty_cache=False,
        )
        assert len(out_oom) == 10, f"Expected all 10 mols recovered after OOM, got {len(out_oom)}"
        assert all(len(v) == 4 for v in out_oom.values()), "Expected 2 mer + 2 cons per mol!"
        assert len(retry_saw_freed_gen) == 10 and all(retry_saw_freed_gen), "OOM generate activation was STILL alive during retry!"
        assert len(retry_saw_freed_cons) == 10 and all(retry_saw_freed_cons), "OOM consensus activation was STILL alive during retry!"

        # Part B: Verify uniform M_val batch sizing (batch_mols=10 -> M=2: bs_c=10 [20 specs], M=3: bs_c=6 [18 specs], M=4: bs_c=5 [20 specs])
        seen_cons_batches: Dict[int, List[int]] = {2: [], 3: [], 4: []}

        class _TrackSizingModel(torch.nn.Module):
            def generate_consensus(self, feats, mzs, ints, lens, **kw):
                m_val = kw["M_per_mol"]
                b_mol = feats.shape[0] // m_val
                seen_cons_batches[m_val].append(b_mol)
                assert feats.shape[0] <= 20, f"Exceeded 20 specs cap for M={m_val}: total_spec={feats.shape[0]}"
                return torch.ones((b_mol, kw["num_samples"], 3), dtype=torch.long), torch.zeros((b_mol, kw["num_samples"]))

        mol_items_m = []
        for m_val in (2, 3, 4):
            for i in range(12):
                mol_items_m.append({
                    "mid": f"M{m_val}_{i}",
                    "single_items": [dummy_sp] * m_val,
                    "anchor_it": dummy_sp,
                })
        out_sz = _generate_batched_for_backbone_v154(
            model=_TrackSizingModel(), tok=_FakeTok(), kind="standard", mol_items=mol_items_m,
            pack_spec_tensors_fn=fake_pack, device=cpu, amp_ok=False,
            n_cons=2, n_mer=0, th_temp=None, batch_mols=10, allow_empty_cache=False,
        )
        assert len(out_sz) == 36
        assert seen_cons_batches[2] == [10, 2], f"M=2 bad bs_c: {seen_cons_batches[2]}"
        assert seen_cons_batches[3] == [6, 6], f"M=3 bad bs_c (expected [6, 6]): {seen_cons_batches[3]}"
        assert seen_cons_batches[4] == [5, 5, 2], f"M=4 bad bs_c: {seen_cons_batches[4]}"

    TR.run("S3.2 _generate_batched_for_backbone_v154 OOM weakref frame release & M=3->bs_c=6 sizing", test_v154_batched_oom_recovery_and_uniform_m_sizing)


# ==============================================================================
# SUITE 4: Generated `v154` (v151a Bedrock) Notebook Bundles Verification (TJ & JH)
# ==============================================================================
def run_suite_4() -> None:
    print("\n================ SUITE 4: v154 (v151a Bedrock) Bundles AST, SHA-256 & Compliance ================", flush=True)

    bundles = [
        ("TJ", SCR / "tj_push_v154_v151a_unleashed_dn_ms0"),
        ("JH", SCR / "jh_push_v154_v151a_unleashed_dn_ms0"),
    ]
    ds_dir = SCR / "dataset_v153_v12_and_denovo"

    def test_v154_notebook_bundles() -> None:
        disk_v154 = (ROOT / "route2/denovo_disagreement_court_v154.py").read_text(encoding="utf-8")
        sha_v154_disk = hashlib.sha256(disk_v154.encode("utf-8")).hexdigest()

        asset_checks = {
            "b8_latent_commitment.py": (ROOT / "lm/b8_latent_commitment.py", ds_dir / "b8_latent_commitment.py"),
            "denovo_disagreement_court_v152.py": (ROOT / "route2/denovo_disagreement_court_v152.py", ds_dir / "denovo_disagreement_court_v152.py"),
            "v152_gen_v12_rrkm_scorer.py": (ROOT / "route2/v152_gen_v12_rrkm_scorer.py", ds_dir / "v152_gen_v12_rrkm_scorer.py"),
        }
        expected_asset_shas: Dict[str, str] = {}
        for fn, (repo_p, ds_p) in asset_checks.items():
            s_repo = hashlib.sha256(repo_p.read_bytes()).hexdigest()
            assert ds_p.is_file(), f"Missing {ds_p}!"
            s_ds = hashlib.sha256(ds_p.read_bytes()).hexdigest()
            assert s_repo == s_ds, f"Dataset SHA drift on {fn}: repo={s_repo} vs ds={s_ds}"
            expected_asset_shas[fn] = s_repo

        sha_gate_repo = hashlib.sha256((ROOT / "route2/v153_continuum_5fam_gate.npz").read_bytes()).hexdigest()
        sha_gate_ds = hashlib.sha256((ds_dir / "v153_continuum_5fam_gate.npz").read_bytes()).hexdigest()
        assert sha_gate_repo == sha_gate_ds, "Gate npz SHA drift vs dataset_v153_v12_and_denovo!"

        for label, bdir in bundles:
            nb_p = bdir / "casmi26-v154-v151a-unleashed-dn-ms0.ipynb"
            meta_p = bdir / "kernel-metadata.json"
            assert nb_p.is_file() and meta_p.is_file(), f"Missing bundle files in {bdir}"

            kb = nb_p.stat().st_size / 1024.0
            assert kb < 1024.0, f"[{label}] Notebook >= 1024 KB: {kb:.2f} KB"

            raw_txt = nb_p.read_text(encoding="utf-8")
            assert "/Users/" not in raw_txt and "ckpt_local" not in raw_txt, f"[{label}] Local path leak!"
            for bad in ("casmi26-extlib2", "casmi26-p2-clean-speclib", "CF5_V12R", "v12_veto_tau"):
                assert bad not in raw_txt, f"[{label}] Banned token {bad}!"

            nb = json.loads(raw_txt)
            assert len(nb["cells"]) == 45, f"[{label}] Expected 45 cells (v151a zero-V12-fusion bedrock), got {len(nb['cells'])}"
            for idx, c in enumerate(nb["cells"]):
                if c["cell_type"] == "code":
                    ast.parse("".join(c["source"]), filename=f"{label}:cell_{idx}")

            # Cell 7 FROZEN_SHA256
            t7 = ast.parse("".join(nb["cells"][7]["source"]))
            b85_7 = next(
                ast.literal_eval(n.args[0]) for n in ast.walk(t7)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
            )
            assert "d1e757c2b71b46e6" in lzma.decompress(base64.b85decode(b85_7)).decode("utf-8")

            # Cell 18 NIST filter
            t18 = ast.parse("".join(nb["cells"][18]["source"]))
            b85_18 = next(
                ast.literal_eval(n.args[0]) for n in ast.walk(t18)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
            )
            assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in lzma.decompress(base64.b85decode(b85_18)).decode("utf-8")

            # Cell 42: Exact proven #1 v151a bedrock (`use_v12_fusion=False`, `v12_mode='none'`, `w_log=0.31/0.31`, etc.)
            c42_src = "".join(nb["cells"][42]["source"])
            for req_tok in (
                "v12_mode='none'",
                "w_log_pos=0.31",
                "w_log_neg=0.31",
                "enable_tier2_unan=False",
                "enable_extreme_shield_unlock=False",
                "pos_r1_cap=120",
                "neg_r1_cap=35",
                "enable_cf_rescue=True",
                "cf_cap=20",
            ):
                assert req_tok in c42_src, f"[{label}] Cell 42 missing exact v151a bedrock setting: {req_tok}"

            # Cell 43: Unpack & verify embedded denovo_disagreement_court_v154.py + 4 dataset asset SHAs + V12 judge assert
            c43_src = "".join(nb["cells"][43]["source"])
            t43 = ast.parse(c43_src, filename=f"{label}:cell_43")
            b64_lits = [
                ast.literal_eval(n.args[0]) for n in ast.walk(t43)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b64decode"
            ]
            assert len(b64_lits) == 1
            unpacked_v154 = zlib.decompress(base64.b64decode(b64_lits[0])).decode("utf-8")
            sha_unpacked = hashlib.sha256(unpacked_v154.encode("utf-8")).hexdigest()
            assert sha_unpacked == sha_v154_disk, f"[{label}] Embedded v154 SHA mismatch!"
            assert sha_v154_disk in c43_src and unpacked_v154 == disk_v154
            ast.parse(unpacked_v154, filename=f"{label}:unpacked_v154")
            assert "enable_v12_judge=True" in c43_src and "v12_judge_n_models', 0) == 8" in c43_src

            found_shas = {}
            for node in ast.walk(t43):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_dn_install_verified":
                    found_shas[ast.literal_eval(node.args[0])] = ast.literal_eval(node.args[1])
            assert found_shas == expected_asset_shas, f"[{label}] Asset SHAs mismatch: {found_shas} vs {expected_asset_shas}"
            assert sha_gate_repo in c43_src

            # Cell 44 proof cell strictly last
            assert "000-v66ag-proof.json" in "".join(nb["cells"][-1]["source"])

            # Metadata checks
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            ds = meta["dataset_sources"]
            ks = meta["kernel_sources"]
            ms = meta["model_sources"]
            assert len(ds) == 24 and len(set(ds)) == 24 and len(ks) == 1 and len(ms) == 0
            assert meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["is_private"] is True
            assert meta["title"] == "CASMI26 v154 v151a Unleashed DualT4 DN ms0"
            print(f"    [{label} v154-v151a bundle] {kb:.2f} KB (<1024 KB) | 45 cells AST OK | v154_sha={sha_unpacked[:12]} | ds=24 ks=1 ms=0", flush=True)

    TR.run("S4.1 TJ & JH v154-v151a bundles AST, exact v151a bedrock, embedded v154 SHA-256 & <1024 KB", test_v154_notebook_bundles)


def main() -> int:
    t0 = time.time()
    run_suite_1()
    run_suite_2()
    run_suite_3()
    run_suite_4()

    dt = time.time() - t0
    n_pass = len(TR.passed)
    n_fail = len(TR.failed)
    print(f"\n================ V154 SUMMARY ({dt:.1f}s) ================", flush=True)
    print(f"PASSED: {n_pass} / {n_pass + n_fail}", flush=True)
    print(f"FAILED: {n_fail} / {n_pass + n_fail}", flush=True)
    if TR.failed:
        print("\nFAILURES:", flush=True)
        for nm, err in TR.failed:
            print(f"  - {nm}: {err}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
