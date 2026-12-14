#!/usr/bin/env python3
"""Automated Invariant & Edge-Case Stress-Test Suite for CASMI26 v153 Final Submissions.

STRICT RULES:
  - Read-only against ./ (never modifies production files).
  - Never imports lightgbm (safe single-process torch CPU execution on macOS).
  - Covers:
      Suite 1: 5-Family Continuum Gate (v153_continuum_5fam_gate.npz + predict_continuum_p_fail),
               smooth_continuum_margins monotonicity & edge cases,
               smooth_continuum_target_idx monotonicity & allow_r1=False R1-lock proof,
               21-feature extract_continuum_features_v153 & Side-2 convergence degenerate inputs.
      Suite 2: All 5 Backbone-8 Architectures via load_any_b8_v153_checkpoint (CPU):
               - E4 standard
               - p2_arm2_wise_best_fp16.pt (Phase-2 latent, 1-layer)
               - E5 latent_v2 (1-layer K12 T6)
               - E1 latent_v2 (2-layer K16 T4 DeepLatentThoughtStep)
               - E3 loop_attnres
               - E6 discrete (K8 V128 rope_preserve=True)
               - p2_grand_champion_joint_garl_fp16.pt (Phase-2 discrete K6 V96 rope_preserve=True)
               Checks strict=True load, exact FP32 fourier_v3.high_inv_wl (~62831.8594),
               forward / discrete forward, .generate(num_samples=2 & 4),
               .generate_consensus(num_samples=2, M_per_mol=2), monkey-patch cleanup, eval/train mode.
      Suite 3: Builder dry-run sanity (build_v153_finale_ladder.py syntax/AST,
               make_cell_denovo_v153 + make_cell_v152_scorer + make_cell_v152_meta +
               make_cell_stage_d_v152 AST & SHA-256 verification, in-memory compliance dry-run).
"""
from __future__ import annotations

import ast
import base64
import copy
import gc
import hashlib
import itertools
import json
import lzma
import math
import os
import re
import sys
import time
import traceback
import weakref
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure lightgbm is never accidentally loaded alongside torch on macOS
assert "lightgbm" not in sys.modules, "lightgbm must NOT be imported in this torch process!"


class TestRunner:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[Tuple[str, str]] = []
        self.findings: List[Tuple[str, str, str]] = []  # (severity, test_name, detail)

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
            tb = traceback.format_exc()
            self.failed.append((name, f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {name} ({dt:.2f}s): {type(e).__name__}: {e}", flush=True)
            print(tb, flush=True)
            return False

    def note_finding(self, severity: str, test_name: str, detail: str) -> None:
        self.findings.append((severity, test_name, detail))
        print(f"  [FINDING/{severity}] {test_name}: {detail}", flush=True)


TR = TestRunner()


# ==============================================================================
# SUITE 1: 5-Family Continuum Gate, Smooth Margins/Target, 21-Feature Extractor
# ==============================================================================
def run_suite_1() -> None:
    print("\n================ SUITE 1: 5-Family Continuum Gate & Math ================", flush=True)
    from route2.denovo_disagreement_court_v152 import (
        ChemEmbedCache,
        compute_side2_5bb_convergence,
        weiszfeld_geometric_median,
    )
    from route2.denovo_disagreement_court_v153 import (
        CONTINUUM_GATE_PARAMS_V153,
        extract_continuum_features_v153,
        predict_continuum_p_fail,
        smooth_continuum_margins,
        smooth_continuum_target_idx,
    )

    gate_path = ROOT / "route2/v153_continuum_5fam_gate.npz"
    assert gate_path.is_file(), f"Missing gate file: {gate_path}"
    z_file = np.load(str(gate_path), allow_pickle=False)
    gate_npz = {k: z_file[k] for k in z_file.files}
    feat_names = [str(x) for x in gate_npz["feats"]]

    # 1.1 Schema & integrity of v153_continuum_5fam_gate.npz
    def test_gate_npz_schema() -> None:
        assert len(feat_names) == 21, f"Expected 21 features, got {len(feat_names)}"
        assert feat_names == list(CONTINUUM_GATE_PARAMS_V153["inv_feats"]), (
            "Feature list mismatch between npz and CONTINUUM_GATE_PARAMS_V153!"
        )
        req_keys = {
            "feats", "medians", "mean", "scale",
            "lr_coef", "lr_intercept", "en_coef", "en_intercept",
            "svc_sv", "svc_dual", "svc_intercept", "svc_gamma", "svc_probA", "svc_probB",
            "rf_feat", "rf_thr", "rf_left", "rf_right", "rf_val", "rf_off",
        }
        for mi in range(5):
            req_keys.update({f"mlp{mi}_w0", f"mlp{mi}_b0", f"mlp{mi}_w1", f"mlp{mi}_b1", f"mlp{mi}_w2", f"mlp{mi}_b2"})
        missing = req_keys - set(gate_npz.keys())
        assert not missing, f"Missing keys in gate_npz: {missing}"

        for k, arr in gate_npz.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.all(np.isfinite(arr)), f"Non-finite value in gate_npz[{k}]!"
        assert np.all(gate_npz["scale"] > 0.0), "Non-positive scale in gate_npz!"
        assert float(gate_npz["svc_gamma"][0]) > 0.0, "Non-positive svc_gamma!"
        assert gate_npz["svc_sv"].shape[1] == 21
        assert gate_npz["svc_sv"].shape[0] == gate_npz["svc_dual"].shape[0]

        # Verify RF tree depth <= 8 (loop bound in predict_continuum_p_fail) & valid node indices
        rf_f, rf_l, rf_r, rf_o, rf_v = (
            gate_npz["rf_feat"], gate_npz["rf_left"], gate_npz["rf_right"],
            gate_npz["rf_off"], gate_npz["rf_val"],
        )
        n_trees = int(len(rf_o) - 1)
        assert n_trees == 150, f"Expected 150 RF trees, got {n_trees}"
        max_dep = 0
        for ti in range(n_trees):
            off = int(rf_o[ti])
            nxt_off = int(rf_o[ti + 1])
            n_nodes = nxt_off - off
            stack = [(0, 0)]
            while stack:
                nd, dep = stack.pop()
                assert 0 <= nd < n_nodes, f"Out-of-bounds RF node {nd} in tree {ti}"
                max_dep = max(max_dep, dep)
                g = off + nd
                ft = int(rf_f[g])
                if ft >= 0:
                    assert 0 <= ft < 21, f"Bad RF feature index {ft}"
                    stack.append((int(rf_l[g]), dep + 1))
                    stack.append((int(rf_r[g]), dep + 1))
                else:
                    val = float(rf_v[g])
                    assert math.isfinite(val) and 0.0 <= val <= 1.0, f"Bad RF leaf val {val}"
        assert max_dep <= 8, f"RF max depth {max_dep} exceeds loop bound 8!"

        # Verify MLP shapes
        for mi in range(5):
            w0, b0 = gate_npz[f"mlp{mi}_w0"], gate_npz[f"mlp{mi}_b0"]
            w1, b1 = gate_npz[f"mlp{mi}_w1"], gate_npz[f"mlp{mi}_b1"]
            w2, b2 = gate_npz[f"mlp{mi}_w2"], gate_npz[f"mlp{mi}_b2"]
            assert w0.shape[0] == 21 and w0.shape[1] == b0.shape[0]
            assert w1.shape[0] == b0.shape[0] and w1.shape[1] == b1.shape[0]
            assert w2.shape[0] == b1.shape[0] and w2.shape[1] == 1 and b2.size == 1

    TR.run("S1.1 gate_npz schema, finiteness, RF depth<=8 & MLP shapes", test_gate_npz_schema)

    # 1.2 predict_continuum_p_fail extreme & degenerate inputs (BOTH 5-fam npz and 2-fam fallback)
    def test_predict_p_fail_extremes() -> None:
        cases: Dict[str, Dict[str, Any]] = {
            "empty_dict": {},
            "all_nan": {k: float("nan") for k in feat_names},
            "all_np_nan": {k: np.nan for k in feat_names},
            "all_pos_inf": {k: float("inf") for k in feat_names},
            "all_neg_inf": {k: float("-inf") for k in feat_names},
            "all_none": {k: None for k in feat_names},
            "mixed_nonfinite": {
                k: [None, float("nan"), float("inf"), float("-inf"), np.float32("nan")][i % 5]
                for i, k in enumerate(feat_names)
            },
            "missing_half_keys": {k: 0.5 for i, k in enumerate(feat_names) if i % 2 == 0},
            "only_one_key": {feat_names[0]: 0.9},
            "unknown_keys_only": {"bogus_a": 123.0, "bogus_b": float("nan")},
            "extreme_pos_1e9": {k: 1e9 for k in feat_names},
            "extreme_neg_1e9": {k: -1e9 for k in feat_names},
            "extreme_alt_1e9": {k: (1e9 if i % 2 == 0 else -1e9) for i, k in enumerate(feat_names)},
            "extreme_pos_1e300": {k: 1e300 for k in feat_names},
            "extreme_neg_1e300": {k: -1e300 for k in feat_names},
            "all_zeros": {k: 0.0 for k in feat_names},
            "all_medians": {k: float(gate_npz["medians"][i]) for i, k in enumerate(feat_names)},
        }

        for mode_label, gobj in [("5fam_npz", gate_npz), ("2fam_fallback", None)]:
            out_map: Dict[str, float] = {}
            for cname, fdict in cases.items():
                p = predict_continuum_p_fail(fdict, gate_npz=gobj)
                assert isinstance(p, float), f"[{mode_label}/{cname}] Expected float, got {type(p)}"
                assert math.isfinite(p), f"[{mode_label}/{cname}] Non-finite p_fail: {p}"
                assert 0.0 <= p <= 1.0, f"[{mode_label}/{cname}] Out of [0,1]: {p}"
                out_map[cname] = p

            # Imputation consistency: empty, all_nan, all_pos_inf, all_neg_inf, all_none, mixed_nonfinite -> EXACT same p_fail
            ref_p = out_map["empty_dict"]
            for equiv in ("all_nan", "all_np_nan", "all_pos_inf", "all_neg_inf", "all_none", "mixed_nonfinite", "unknown_keys_only"):
                assert abs(out_map[equiv] - ref_p) < 1e-12, (
                    f"[{mode_label}] Imputation mismatch: {equiv}={out_map[equiv]} vs empty={ref_p}"
                )
            if mode_label == "5fam_npz":
                assert abs(out_map["all_medians"] - ref_p) < 1e-12, (
                    f"[5fam_npz] all_medians={out_map['all_medians']} != empty={ref_p}"
                )

            # Random stress: 200 random vectors including extreme outliers & NaNs
            rng = np.random.default_rng(153)
            for _ in range(200):
                d = {}
                for k in feat_names:
                    r = rng.random()
                    if r < 0.15:
                        continue
                    elif r < 0.25:
                        d[k] = float("nan")
                    elif r < 0.30:
                        d[k] = float("inf") if rng.random() < 0.5 else float("-inf")
                    elif r < 0.45:
                        d[k] = float(rng.choice([-1e9, 1e9, -1e6, 1e6]))
                    else:
                        d[k] = float(rng.normal(0.0, 5.0))
                p = predict_continuum_p_fail(d, gate_npz=gobj)
                assert isinstance(p, float) and math.isfinite(p) and 0.0 <= p <= 1.0

            # Directional sanity: confident DB vs collapsed DB synthetic profiles
            confident_db = {
                "dr_vs_fw_k1": 0.0, "dr_vs_fw_k3": 0.0, "dr_vs_fw_k5": 0.0,
                "inter_k1_mean": 0.0, "inter_k1_max": 0.0, "inter_k3_mean": 0.0, "fw_inter_k1": 0.0,
                "r1_vs_allmed": 0.0, "intra_top5_scatter": 0.05, "dr_gap_med": -3.5, "fw_gap_med": -4.0,
                "c2_r1": 0.90, "c2_m5": 0.90, "c2_gap": 0.40,
                "v10_r1": 0.90, "v10_m5": 0.90, "v10_gap": 0.40,
                "t1_mean_mrr": 1.0, "mean_rho": 0.95, "n_distinct_t1_frac": 0.15, "n_distinct_fm_frac": 0.15,
            }
            collapsed_db = {
                "dr_vs_fw_k1": 0.85, "dr_vs_fw_k3": 0.70, "dr_vs_fw_k5": 0.55,
                "inter_k1_mean": 0.80, "inter_k1_max": 0.95, "inter_k3_mean": 0.65, "fw_inter_k1": 0.75,
                "r1_vs_allmed": 0.70, "intra_top5_scatter": 0.65, "dr_gap_med": -0.3, "fw_gap_med": -0.3,
                "c2_r1": 0.08, "c2_m5": 0.12, "c2_gap": 0.005,
                "v10_r1": 0.05, "v10_m5": 0.10, "v10_gap": 0.005,
                "t1_mean_mrr": 0.12, "mean_rho": -0.15, "n_distinct_t1_frac": 1.0, "n_distinct_fm_frac": 0.85,
            }
            p_conf = predict_continuum_p_fail(confident_db, gate_npz=gobj)
            p_coll = predict_continuum_p_fail(collapsed_db, gate_npz=gobj)
            assert p_conf < 0.25 and p_coll > 0.75 and p_coll > p_conf + 0.50, (
                f"[{mode_label}] Bad calibration direction: conf={p_conf:.4f}, coll={p_coll:.4f}"
            )
            print(f"    [{mode_label}] empty={ref_p:.4f} | conf={p_conf:.4f} | coll={p_coll:.4f} | +1e9={out_map['extreme_pos_1e9']:.4f} | -1e9={out_map['extreme_neg_1e9']:.4f}", flush=True)

    TR.run("S1.2 predict_continuum_p_fail NaN/Inf/+-1e9/empty/directionality (5fam & 2fam)", test_predict_p_fail_extremes)

    # 1.3 smooth_continuum_margins exact monotonicity & boundary check
    def test_smooth_margins_monotonicity() -> None:
        ps = np.linspace(0.0, 1.0, 1001)
        m_keys = ["req_c2", "req_v10", "req_dr", "req_fw", "req_neg_b8", "req_v12", "req_rrkm"]
        prev = smooth_continuum_margins(float(ps[0]))
        for p in ps[1:]:
            cur = smooth_continuum_margins(float(p))
            assert 0.0 <= cur["u"] <= 1.0
            assert cur["u"] >= prev["u"] - 1e-15, f"u not non-decreasing at p={p}"
            if 0.30 < p <= 0.90:
                assert cur["u"] > prev["u"], f"u not strictly increasing at p={p}"
            for k in m_keys:
                assert math.isfinite(cur[k]) and cur[k] > 0.0, f"{k} invalid at p={p}: {cur[k]}"
                assert cur[k] <= prev[k] + 1e-15, f"{k} not non-increasing at p={p}"
                if 0.30 < p <= 0.90:
                    assert cur[k] < prev[k], f"{k} not strictly decreasing at p={p}"
            prev = cur

        # Exact endpoint checks
        m0 = smooth_continuum_margins(0.0)
        m30 = smooth_continuum_margins(0.30)
        m60 = smooth_continuum_margins(0.60)
        m90 = smooth_continuum_margins(0.90)
        m100 = smooth_continuum_margins(1.0)
        assert m0 == m30 and abs(m30["u"] - 0.0) < 1e-12
        assert abs(m30["req_c2"] - 0.12) < 1e-12 and abs(m30["req_dr"] - 30.0) < 1e-12
        assert abs(m60["u"] - 0.5) < 1e-12 and abs(m60["req_c2"] - 0.09) < 1e-12
        assert m90 == m100 and abs(m90["u"] - 1.0) < 1e-12
        assert abs(m90["req_c2"] - 0.06) < 1e-12 and abs(m90["req_dr"] - 16.0) < 1e-12

        # Out-of-range finite clamps & non-finite conservative u=0.0 clamps (#13 fix!)
        assert smooth_continuum_margins(-1e9) == m30
        assert smooth_continuum_margins(1e9) == m90
        for bad_pf in (float("nan"), float("inf"), float("-inf")):
            m_bad = smooth_continuum_margins(bad_pf)
            assert m_bad == m30 and m_bad["u"] == 0.0, (
                f"Expected conservative u=0.0 for non-finite p_fail={bad_pf}, got {m_bad}"
            )

    TR.run("S1.3 smooth_continuum_margins monotonicity & boundary checks", test_smooth_margins_monotonicity)

    # 1.4 smooth_continuum_target_idx monotonicity & allow_r1=False NEVER returns 0 proof
    def test_smooth_target_idx_invariants() -> None:
        ps = sorted(set(list(np.linspace(0.0, 1.0, 1001)) + [
            0.279999999, 0.28, 0.299999999, 0.30, 0.399999999, 0.40, 0.479999999, 0.48,
            0.559999999, 0.56, 0.719999999, 0.72, 0.849999999, 0.85,
            0.859999999, 0.86, 1.0,
        ]))
        extreme_ps = [-1e9, -1.0, 1.5, 1e9, float("inf"), float("-inf"), float("nan")]
        r1_mins = [0.86, 0.85, 0.72, 0.50, 0.0, -1e9]

        # Exhaustive R1-lock proof for allow_r1=False
        for r1_min in r1_mins:
            for s2c, s2e, sr1, sr2 in itertools.product([False, True], repeat=4):
                for p in ps + extreme_ps:
                    idx = smooth_continuum_target_idx(
                        p_fail=p, allow_r1=False, r1_pfail_min=r1_min,
                        side2_converged=s2c, side2_extreme=s2e,
                        strong_r1_dom=sr1, strong_r2_dom=sr2,
                    )
                    assert idx != 0, (
                        f"CRITICAL R1 LOCK VIOLATION! allow_r1=False returned 0 for "
                        f"p={p}, r1_min={r1_min}, flags={(s2c, s2e, sr1, sr2)}"
                    )
                    assert idx in (None, 1, 2, 3, 4, 5)

        # Exhaustive monotonicity proof across BOTH allow_r1=False and allow_r1=True
        for allow_r1 in (False, True):
            for r1_min in r1_mins:
                for s2c, s2e, sr1, sr2 in itertools.product([False, True], repeat=4):
                    prev_rank = 999  # None -> 999
                    for p in ps:
                        idx = smooth_continuum_target_idx(
                            p_fail=p, allow_r1=allow_r1, r1_pfail_min=r1_min,
                            side2_converged=s2c, side2_extreme=s2e,
                            strong_r1_dom=sr1, strong_r2_dom=sr2,
                        )
                        cur_rank = 999 if idx is None else idx
                        assert cur_rank <= prev_rank, (
                            f"Non-monotonic target_idx! p={p}, prev={prev_rank}, cur={cur_rank}, "
                            f"allow_r1={allow_r1}, r1_min={r1_min}, flags={(s2c, s2e, sr1, sr2)}"
                        )
                        prev_rank = cur_rank

        # Exact bin checks with allow_r1=True, r1_pfail_min=0.86, all flags True (#13 fix: @R6 floor aligned to 0.28!)
        assert smooth_continuum_target_idx(0.279999, True, 0.86, True, True, True, True) is None
        assert smooth_continuum_target_idx(0.28, True, 0.86, True, True, True, True) == 5
        assert smooth_continuum_target_idx(0.30, True, 0.86, True, True, True, True) == 5
        assert smooth_continuum_target_idx(0.40, True, 0.86, True, True, True, True) == 4
        assert smooth_continuum_target_idx(0.48, True, 0.86, True, True, True, True) == 3
        assert smooth_continuum_target_idx(0.56, True, 0.86, True, True, True, True) == 2
        assert smooth_continuum_target_idx(0.72, True, 0.86, True, True, True, True) == 1
        assert smooth_continuum_target_idx(0.859, True, 0.86, True, True, True, True) == 1
        assert smooth_continuum_target_idx(0.86, True, 0.86, True, True, True, True) == 0
        # Without strong_r1_dom or side2_extreme -> stays at R2 (1) even when p=0.99 & allow_r1=True
        assert smooth_continuum_target_idx(0.99, True, 0.86, True, False, True, True) == 1
        assert smooth_continuum_target_idx(0.99, True, 0.86, True, True, False, True) == 1
        # Without side2_converged or strong_r2_dom -> falls back to R3 (2) even at p=0.99
        assert smooth_continuum_target_idx(0.99, False, 0.86, False, True, True, True) == 2
        assert smooth_continuum_target_idx(0.99, False, 0.86, True, True, True, False) == 2
        # NaN safety -> returns None
        assert smooth_continuum_target_idx(float("nan"), True, 0.86, True, True, True, True) is None

    TR.run("S1.4 smooth_continuum_target_idx monotonicity & allow_r1=False NEVER returns 0", test_smooth_target_idx_invariants)

    # 1.5 extract_continuum_features_v153 on degenerate inputs + pipe into predict_continuum_p_fail
    def test_extract_continuum_features_degenerate() -> None:
        emb_cache = ChemEmbedCache()
        valid_smis = [
            "CCO", "CC(=O)O", "c1ccccc1", "c1ccc(O)cc1", "CC(C)O",
            "CCCN", "c1ccncc1", "CCOC(=O)C", "CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O",
        ]
        methods = ("dreams", "c2", "v10", "v9", "gl", "ice")

        nan_arr = np.full(len(valid_smis), np.nan, dtype=np.float64)
        inf_arr = np.full(len(valid_smis), np.inf, dtype=np.float64)
        ninf_arr = np.full(len(valid_smis), -np.inf, dtype=np.float64)
        const_arr = np.full(len(valid_smis), 0.42, dtype=np.float64)
        one_finite = np.array([0.8] + [np.nan] * (len(valid_smis) - 1), dtype=np.float64)
        two_finite = np.array([0.8, 0.2] + [np.nan] * (len(valid_smis) - 2), dtype=np.float64)
        valid_scores = np.linspace(0.95, 0.15, len(valid_smis))

        degenerate_cases: List[Tuple[str, List[str], Dict[str, Optional[dict]]]] = [
            ("realistic_10cands", valid_smis, {
                m: dict(zip(valid_smis, valid_scores - 0.03 * i)) for i, m in enumerate(methods)
            }),
            ("empty_L_empty_dicts", [], {}),
            ("empty_L_with_dicts", [], {m: {"CCO": 0.5, "c1ccccc1": 0.2} for m in methods}),
            ("nonempty_L_empty_method_dicts", valid_smis, {}),
            ("nonempty_L_all_none_dicts", valid_smis, {m: None for m in methods}),
            ("nonempty_L_all_empty_subdicts", valid_smis, {m: {} for m in methods}),
            ("all_nan_arrays_in_dicts", valid_smis, {m: dict(zip(valid_smis, nan_arr)) for m in methods}),
            ("all_pos_inf_arrays_in_dicts", valid_smis, {m: dict(zip(valid_smis, inf_arr)) for m in methods}),
            ("all_neg_inf_arrays_in_dicts", valid_smis, {m: dict(zip(valid_smis, ninf_arr)) for m in methods}),
            ("all_constant_scores_zero_std", valid_smis, {m: dict(zip(valid_smis, const_arr)) for m in methods}),
            ("only_1_finite_per_method", valid_smis, {m: dict(zip(valid_smis, one_finite)) for m in methods}),
            ("only_2_finite_per_method", valid_smis, {m: dict(zip(valid_smis, two_finite)) for m in methods}),
            ("single_candidate", ["CCO"], {m: {"CCO": 0.7} for m in methods}),
            ("duplicate_all_same_smiles", ["CCO"] * 6, {m: {"CCO": 0.7} for m in methods}),
            ("duplicate_mixed_smiles", ["CCO", "CCO", "c1ccccc1", "CC(=O)O", "CCO"], {
                m: {"CCO": 0.9 - 0.1 * i, "c1ccccc1": 0.5, "CC(=O)O": 0.2} for i, m in enumerate(methods)
            }),
            ("all_invalid_smiles", ["NOT_A_SMILES", "C(C", "???", "", "XYZ123"], {
                m: {"NOT_A_SMILES": 0.9, "C(C": 0.7, "???": 0.5, "": 0.3, "XYZ123": 0.1} for m in methods
            }),
            ("mixed_valid_invalid_r1_invalid", ["INVALID_R1", "CCO", "c1ccccc1", "BAD(((", "CC(=O)O"], {
                m: {"INVALID_R1": 0.9, "CCO": 0.7, "c1ccccc1": 0.5, "BAD(((": 0.3, "CC(=O)O": 0.1}
                for m in methods
            }),
            ("all_empty_string_smiles", ["", "", ""], {m: {"": 0.5} for m in methods}),
            ("extreme_outlier_scores", valid_smis, {
                m: dict(zip(valid_smis, np.linspace(1e9, -1e9, len(valid_smis)))) for m in methods
            }),
            ("single_atom_methane_edge", ["C", "CC", "CCC", "CCCC"], {
                m: {"C": 0.8, "CC": 0.6, "CCC": 0.4, "CCCC": 0.2} for m in methods
            }),
        ]

        for cname, L, mdicts in degenerate_cases:
            f21 = extract_continuum_features_v153(L, mdicts, emb_cache, fm_cache={})
            assert list(f21.keys()) == feat_names, f"[{cname}] Key mismatch: {list(f21.keys())}"
            for fk, fv in f21.items():
                assert isinstance(fv, float), f"[{cname}] Feature {fk} not float: {type(fv)}"
                assert not math.isinf(fv), f"[{cname}] Feature {fk} is Inf!"
            # End-to-end into BOTH 5-fam and 2-fam gate
            p5 = predict_continuum_p_fail(f21, gate_npz=gate_npz)
            p2 = predict_continuum_p_fail(f21, gate_npz=None)
            assert math.isfinite(p5) and 0.0 <= p5 <= 1.0, f"[{cname}] Bad 5fam p_fail: {p5}"
            assert math.isfinite(p2) and 0.0 <= p2 <= 1.0, f"[{cname}] Bad 2fam p_fail: {p2}"

        # Also check raw numpy array directly passed in method_dicts (type violation probe)
        try:
            _ = extract_continuum_features_v153(valid_smis, {"c2": nan_arr}, emb_cache)  # type: ignore[dict-item]
        except ValueError as ve:
            if "ambiguous" in str(ve):
                TR.note_finding(
                    "INFO",
                    "extract_continuum_features_v153(raw ndarray)",
                    "Passing a raw np.ndarray as a value inside method_dicts raises ValueError at `if not sdict:` "
                    "(expected since type contract is Dict[str, Optional[dict]]; dict of NaN values works cleanly).",
                )

    TR.run("S1.5 extract_continuum_features_v153 degenerate inputs -> 21 feats -> finite p_fail", test_extract_continuum_features_degenerate)

    # 1.6 Bonus: Weiszfeld geometric median & Side-2 convergence degenerate inputs
    def test_side2_and_weiszfeld_degenerate() -> None:
        emb_cache = ChemEmbedCache()
        assert weiszfeld_geometric_median([]) is None
        e_cco = emb_cache.get("CCO")
        assert e_cco is not None
        m1 = weiszfeld_geometric_median([e_cco])
        assert m1 is not None and np.all(np.isfinite(m1)) and abs(np.linalg.norm(m1) - 1.0) < 1e-4
        # Identical duplicate vectors
        m_dup = weiszfeld_geometric_median([e_cco, e_cco, e_cco])
        assert m_dup is not None and np.all(np.isfinite(m_dup)) and abs(np.linalg.norm(m_dup) - 1.0) < 1e-4
        # Side-2 convergence on empty, single-bb, invalid-smiles, duplicate-smiles
        for bb_dict in [
            {},
            {"bb1": []},
            {"bb1": ["INVALID_SMI"]},
            {"bb1": ["CCO"], "bb2": ["CCO"]},
            {"bb1": ["CCO", "CC(=O)O"], "bb2": ["c1ccccc1", "BAD("]},
        ]:
            s2 = compute_side2_5bb_convergence(bb_dict, emb_cache)
            assert "n_bb_exact" in s2 and "inter_5bb_med_dist" in s2 and "intra_bb_scatter" in s2

    TR.run("S1.6 weiszfeld_geometric_median & compute_side2_5bb_convergence degenerate inputs", test_side2_and_weiszfeld_degenerate)

    # 1.7 Bonus: CC0-1.0 1-step SMARTS biotransform degenerate & exact-mass tests
    def test_smarts_biotransform_edge_cases() -> None:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        from route2.denovo_disagreement_court_v152 import generate_1step_biotransform_analogs

        # Degenerate inputs
        assert generate_1step_biotransform_analogs([], 200.0, set()) == []
        assert generate_1step_biotransform_analogs(["CCO"], 40.0, set()) == []  # mass <= 50 guard
        assert generate_1step_biotransform_analogs(["NOT_A_SMILES", ""], 200.0, set()) == []
        assert generate_1step_biotransform_analogs(["C" * 100], 1400.0, set()) == []  # >92 atoms guard
        # Note: max_out=0 check
        assert generate_1step_biotransform_analogs(["c1ccc(O)cc1"], 108.05751488, set(), max_out=0) == []

        # Positive exact-mass test: phenol (94.041865) + CH2 (+14.015650) -> anisole / cresol (108.057515)
        anisole_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("COc1ccccc1")))
        prods = generate_1step_biotransform_analogs(["c1ccc(O)cc1"], anisole_mass, set(), ppm_tol=4.5, max_out=8)
        assert len(prods) >= 1, f"Expected >=1 +CH2 product from phenol, got {prods}"
        seen_iks = set()
        for psmi, pik in prods:
            pm = Chem.MolFromSmiles(psmi)
            assert pm is not None and "." not in psmi and ";" not in psmi
            pmass = float(rdMolDescriptors.CalcExactMolWt(pm))
            assert abs(pmass - anisole_mass) <= max(0.0025, anisole_mass * 4.5e-6)
            assert pik not in seen_iks
            seen_iks.add(pik)
        # Excluding all found ik14s returns empty
        assert generate_1step_biotransform_analogs(["c1ccc(O)cc1"], anisole_mass, seen_iks, ppm_tol=4.5, max_out=8) == []

    TR.run("S1.7 generate_1step_biotransform_analogs degenerate & exact-mass <=4.5ppm tests", test_smarts_biotransform_edge_cases)


# ==============================================================================
# SUITE 2: All 5 Backbone-8 Architectures via load_any_b8_v153_checkpoint (CPU)
# ==============================================================================
def run_suite_2() -> None:
    print("\n================ SUITE 2: All 5 Backbone-8 Architectures (CPU) ================", flush=True)
    from lm.b8_latent_commitment import (
        DeepLatentThoughtStep,
        DiscreteThoughtBackbone8,
        LatentThinkingBackbone8,
        LoopedAttnResEncoderHook,
    )
    from lm.backbone8_eval_950 import pack_spec_tensors, prep_single_spec
    from lm.dca_residual import DCASpectralSmilesTransformer
    from route2.denovo_disagreement_court_v153 import load_any_b8_v153_checkpoint

    checkpoints = [
        (
            "E4_standard",
            ROOT / "results/v153_denovo_search/E3/v153_search_out/E4_RANDSMILES_PAFT_Q65_winner_fp16.pt",
            "standard",
            DCASpectralSmilesTransformer,
        ),
        (
            "P2_arm2_latent_1layer",
            SCR / "dataset_v150_unified_assets/p2_arm2_wise_best_fp16.pt",
            "latent",
            LatentThinkingBackbone8,
        ),
        (
            "E5_latent_v2_1layer_K12T6",
            ROOT / "results/v153_denovo_search/E5/v153_search_out/E5_LATENT_DEEP_T6_MATCH_winner_fp16.pt",
            "latent_v2",
            LatentThinkingBackbone8,
        ),
        (
            "E1_latent_v2_2layer_K16T4",
            ROOT / "results/v153_denovo_search/E1/E1_LATENT_2LAYER_K16_T4_winner_fp16.pt",
            "latent_v2",
            LatentThinkingBackbone8,
        ),
        (
            "E3_loop_attnres",
            ROOT / "results/v153_denovo_search/E3/v153_search_out/E3_LOOP_DEC_ATTNRES_winner_fp16.pt",
            "loop_attnres",
            LoopedAttnResEncoderHook,
        ),
        (
            "E6_discrete_K8V128",
            ROOT / "results/v153_denovo_search/E6/E6_DISC_JQ_BIGV_K8V128_winner_fp16.pt",
            "discrete",
            DiscreteThoughtBackbone8,
        ),
        (
            "P2_grand_champ_discrete_K6V96",
            SCR / "dataset_v150_unified_assets/p2_grand_champion_joint_garl_fp16.pt",
            "discrete",
            DiscreteThoughtBackbone8,
        ),
    ]

    cpu = torch.device("cpu")

    def make_synthetic_specs(scaler: Any, n_specs: int = 4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        items = []
        base_feat = np.asarray(scaler.median, dtype=np.float32).copy()
        for si in range(n_specs):
            f = base_feat.copy()
            f[1] = 280.12 + 10.0 * (si // 2)  # same precursor per pair for M_per_mol=2
            f[2] = 20.0 + 15.0 * (si % 2)     # diverse collision energy
            mzs = np.array([55.0548, 77.0391, 91.0548, 105.0340, 119.0497, 135.0446, 151.0395, 179.0708, 207.0657, 263.1045], dtype=np.float32)
            its = np.array([0.15, 0.30, 0.65, 1.00, 0.45, 0.80, 0.50, 0.25, 0.40, 0.20], dtype=np.float32) * (0.9 + 0.05 * si)
            it = prep_single_spec({"feat": f, "mz": mzs, "it": its}, scaler)[:4]
            items.append(it)
        return pack_spec_tensors(items, cpu)

    def make_tgt_tokens(tok: Any, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Simple valid SMILES "c1ccccc1O"
        ids = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize("c1ccccc1O")]
        tin = torch.tensor([[tok.bos_idx] + ids] * batch_size, dtype=torch.long, device=cpu)
        tout = torch.tensor([ids + [tok.eos_idx]] * batch_size, dtype=torch.long, device=cpu)
        return tin, tout

    for label, ckpt_path, expected_kind, expected_cls in checkpoints:
        def _test_one(
            _label=label, _ckpt=ckpt_path, _ekind=expected_kind, _ecls=expected_cls
        ) -> None:
            assert _ckpt.is_file(), f"Checkpoint missing: {_ckpt}"
            torch.manual_seed(153)

            # 1. strict=True load
            model, tok, scaler, ck, kind = load_any_b8_v153_checkpoint(_ckpt, device=cpu)
            try:
                assert kind == _ekind, f"Expected kind={_ekind}, got {kind}"
                assert isinstance(model, _ecls), f"Expected {_ecls.__name__}, got {type(model).__name__}"
                assert not model.training, "Model should be in eval() mode after loading!"

                if _label == "E1_latent_v2_2layer_K16T4":
                    assert isinstance(model.reasoner.step_block, DeepLatentThoughtStep), (
                        "E1 should use 2-layer DeepLatentThoughtStep!"
                    )
                    assert model.reasoner.n_thoughts == 16 and model.eval_think_steps >= 6
                elif _label == "E5_latent_v2_1layer_K12T6":
                    assert model.reasoner.n_thoughts == 12 and model.eval_think_steps == 6
                elif _label == "E6_discrete_K8V128":
                    assert model.n_thought_vocab == 128 and model.n_thought_steps == 8 and model.rope_preserve is True
                elif _label == "P2_grand_champ_discrete_K6V96":
                    assert model.n_thought_vocab == 96 and model.n_thought_steps == 6 and model.rope_preserve is True

                # 2. Exact FP32 Fourier buffer & physics buffer preservation
                base_mod = model if isinstance(model, DCASpectralSmilesTransformer) else model.base
                hi = base_mod.fourier_v3.high_inv_wl
                assert hi.dtype == torch.float32, f"high_inv_wl dtype is {hi.dtype}, expected float32!"
                fmax = float(hi.max().item())
                assert abs(fmax - 62831.8594) < 0.05, f"Corrupted high_inv_wl max={fmax} (FP16 would be 62816.0)!"
                assert abs(float(base_mod.feat_median[1].item()) - float(scaler.median[1])) < 1e-4
                assert abs(float(base_mod.feat_scale[1].item()) - float(scaler.scale[1])) < 1e-4
                for bname, buf in model.named_buffers():
                    assert buf.dtype != torch.float16, f"Buffer {bname} is float16!"
                    if buf.is_floating_point():
                        assert torch.isfinite(buf).all(), f"Non-finite buffer {bname}!"

                # 3. Forward pass
                feats4, mzs4, ints4, lens4 = make_synthetic_specs(scaler, n_specs=4)
                feats2, mzs2, ints2, lens2 = feats4[:2], mzs4[:2], ints4[:2], lens4[:2]
                feats1, mzs1, ints1, lens1 = feats4[:1], mzs4[:1], ints4[:1], lens4[:1]
                tin2, tout2 = make_tgt_tokens(tok, batch_size=2)
                base_vocab = len(tok)

                with torch.no_grad():
                    if _ekind == "discrete":
                        # Check whether generic forward() is unimplemented (expected design for DiscreteThoughtBackbone8)
                        try:
                            _ = model(feats2, mzs2, ints2, lens2, tin2)
                        except NotImplementedError:
                            TR.note_finding(
                                "INFO",
                                f"{_label}.forward()",
                                "DiscreteThoughtBackbone8 does not implement generic forward() (raises NotImplementedError); "
                                "uses score_joint_thought_smiles() & forward_commitment_jq() instead.",
                            )
                        # Test discrete forward paths: sample_thoughts_from_mem + score_joint_thought_smiles + forward_commitment_jq
                        mem, pad_m, eh, xl = type(model.base).encode_with_history(model.base, feats2, mzs2, ints2, lens2)
                        z_ids = model.sample_thoughts_from_mem(mem, pad_m, eh, xl, num_thoughts=1, temperature=0.8)
                        assert z_ids.shape == (2, model.n_thought_steps)
                        assert int(z_ids.min()) >= model.thought_start_id and int(z_ids.max()) < model.thought_end_id
                        z_lp, s_lp, th_ent = model.score_joint_thought_smiles(
                            feats2, mzs2, ints2, lens2, z_ids, tin2, tout2,
                            pad_idx=tok.pad_idx, amp_ok=False,
                        )
                        assert z_lp.shape == (2,) and s_lp.shape == (2,)
                        assert torch.isfinite(z_lp).all() and torch.isfinite(s_lp).all() and torch.isfinite(th_ent)
                        loss_jq, diag_jq = model.forward_commitment_jq(
                            feats2, mzs2, ints2, lens2, tin2, tout2,
                            pad_idx=tok.pad_idx, num_thoughts=2, amp_ok=False,
                        )
                        assert torch.isfinite(loss_jq) and all(math.isfinite(v) for v in diag_jq.values())
                    else:
                        logits = model(feats2, mzs2, ints2, lens2, tin2)
                        assert logits.shape == (2, tin2.shape[1], base_vocab), f"Bad logits shape: {logits.shape}"
                        assert torch.isfinite(logits).all(), "Non-finite logits in forward()!"

                # 4. .generate(num_samples=2) on B=1 and B=2
                orig_enc_fn = base_mod.encode_with_history
                g1 = model.generate(feats1, mzs1, ints1, lens1, num_samples=2, max_len=14, temperature=0.85, top_p=0.95)
                assert isinstance(g1, torch.Tensor) and g1.dtype == torch.long
                assert g1.shape[0] == 1 and g1.shape[1] == 2 and g1.shape[2] >= 2, f"Bad g1 shape: {g1.shape}"
                assert int(g1.min()) >= 0 and int(g1.max()) < base_vocab, (
                    f"Invalid token IDs in g1: [{int(g1.min())}, {int(g1.max())}] vs vocab {base_vocab}"
                )
                assert torch.all(g1[:, :, 0] == tok.bos_idx), "First generated token must be BOS!"
                decoded_g1 = [tok.decode(row.tolist()) for row in g1[0]]
                assert all(isinstance(s, str) for s in decoded_g1)

                # Also test B=2 with num_samples=4 (activates multi_temp_schedule >= 4 branch!)
                g2 = model.generate(
                    feats2, mzs2, ints2, lens2, num_samples=4, max_len=12,
                    temperature=0.85, top_p=0.95, multi_temp_schedule=True,
                )
                assert g2.shape[0] == 2 and g2.shape[1] == 4 and g2.shape[2] >= 2, f"Bad g2 shape: {g2.shape}"
                assert int(g2.min()) >= 0 and int(g2.max()) < base_vocab

                # Verify monkey-patch encode_with_history was cleanly restored
                assert base_mod.encode_with_history == orig_enc_fn, "Monkey-patch leak on base.encode_with_history after generate!"

                # 5. .generate_consensus(num_samples=2, M_per_mol=2) on B_mol=1 (2 specs) and B_mol=2 (4 specs)
                gc1, lp1 = model.generate_consensus(feats2, mzs2, ints2, lens2, num_samples=2, M_per_mol=2, max_len=14)
                assert isinstance(gc1, torch.Tensor) and gc1.dtype == torch.long
                assert gc1.shape[0] == 1 and gc1.shape[1] == 2 and gc1.shape[2] >= 2, f"Bad gc1 shape: {gc1.shape}"
                assert lp1.shape == (1, 2) and torch.isfinite(lp1).all(), f"Bad lp1: {lp1}"
                assert int(gc1.min()) >= 0 and int(gc1.max()) < base_vocab
                assert torch.all(gc1[:, :, 0] == tok.bos_idx)
                decoded_gc1 = [tok.decode(row.tolist()) for row in gc1[0]]
                assert all(isinstance(s, str) for s in decoded_gc1)

                gc2, lp2 = model.generate_consensus(feats4, mzs4, ints4, lens4, num_samples=2, M_per_mol=2, max_len=12)
                assert gc2.shape[0] == 2 and gc2.shape[1] == 2 and gc2.shape[2] >= 2, f"Bad gc2 shape: {gc2.shape}"
                assert lp2.shape == (2, 2) and torch.isfinite(lp2).all()
                assert int(gc2.min()) >= 0 and int(gc2.max()) < base_vocab
                assert base_mod.encode_with_history == orig_enc_fn, "Monkey-patch leak after generate_consensus!"

                # 6. Verify eval() enforcement after .train() on LoopedAttnResEncoderHook (#14 fix!)
                if _ekind == "loop_attnres":
                    model.train()
                    assert model.training and model.drop.training
                    _ = model.generate(feats1, mzs1, ints1, lens1, num_samples=2, max_len=6, temperature=0.85)
                    assert (not model.training) and (not model.drop.training), (
                        "LoopedAttnResEncoderHook.generate() failed to switch self/self.drop to eval()!"
                    )
                    model.train()
                    assert model.training and model.drop.training
                    _ = model.generate_consensus(feats2, mzs2, ints2, lens2, num_samples=2, M_per_mol=2, max_len=6)
                    assert (not model.training) and (not model.drop.training), (
                        "LoopedAttnResEncoderHook.generate_consensus() failed to switch self/self.drop to eval()!"
                    )

                # 7. Extra arch-specific edge-case probes
                if _ekind == "discrete":
                    # Greedy temperature=0.0, num_samples=1, thought_temp=0.0, consensus num_samples=1
                    g_gr = model.generate(feats1, mzs1, ints1, lens1, num_samples=1, max_len=10, temperature=0.0, thought_temp=0.0)
                    assert g_gr.ndim == 2 and g_gr.shape[0] == 1 and int(g_gr.max()) < base_vocab
                    gc_s1, lp_s1 = model.generate_consensus(feats2, mzs2, ints2, lens2, num_samples=1, M_per_mol=2, max_len=10, thought_temp=0.8)
                    assert gc_s1.shape[0] == 1 and gc_s1.shape[1] == 1 and torch.isfinite(lp_s1).all()
                elif _ekind in ("latent", "latent_v2"):
                    # Verify think_steps clamping across [1, 6, 20 (>max_steps=12)]
                    with torch.no_grad():
                        for ts in (1, 6, 20):
                            lg_ts = model(feats1, mzs1, ints1, lens1, tin2[:1], think_steps=ts)
                            assert lg_ts.shape == (1, tin2.shape[1], base_vocab) and torch.isfinite(lg_ts).all()

                print(
                    f"    [{_label}] kind={kind} | high_inv_wl={fmax:.4f} ({hi.dtype}) | "
                    f"gen={tuple(g1.shape)} cons={tuple(gc1.shape)} | sample={decoded_g1[0][:32]!r}",
                    flush=True,
                )
            finally:
                del model
                gc.collect()

        TR.run(f"S2.{label} strict=True + FP32 Fourier + forward + generate + generate_consensus", _test_one)

    # 2B. Verify strict=True + exact FP32 Fourier across ALL remaining v153 search winners & Phase-1/2 checkpoints
    def test_remaining_checkpoints_strict_fp32() -> None:
        remaining = [
            (ROOT / "results/v153_denovo_search/E7/E7_HEAVYNP_NEG_CURRIC_PAFT_winner_fp16.pt", "standard"),
            (ROOT / "results/v153_denovo_search/E9/v153_search_out/E9_RAND_LATENT_T6_COMBO_winner_fp16.pt", "latent_v2"),
            (ROOT / "results/v153_denovo_search/E9/v153_search_out/E10_RAND_LOOP_ATTNRES_COMBO_winner_fp16.pt", "loop_attnres"),
            (ROOT / "results/v153_denovo_search/E11/E11_RAND_HEAVYNP_PAFT_Q68_winner_fp16.pt", "standard"),
            (SCR / "dataset_v150_unified_assets/arm1_b8_v4_paft_best_fp16.pt", "standard"),
            (SCR / "dataset_v150_unified_assets/arm4_b8_garl_best_fp16.pt", "standard"),
            (SCR / "dataset_v150_unified_assets/p2_q_anneal_95_50_fp16.pt", "discrete"),
            (SCR / "dataset_v150_unified_assets/backbone10_multispec_swa_fp16.pt", "standard"),
        ]
        for ck_p, exp_k in remaining:
            assert ck_p.is_file(), f"Missing checkpoint: {ck_p}"
            m, _tok, _sc, _ck, k = load_any_b8_v153_checkpoint(ck_p, device=cpu)
            try:
                assert k == exp_k, f"{ck_p.name}: expected {exp_k}, got {k}"
                b = m if isinstance(m, DCASpectralSmilesTransformer) else m.base
                hi = b.fourier_v3.high_inv_wl
                assert hi.dtype == torch.float32
                assert abs(float(hi.max().item()) - 62831.8594) < 0.05
            finally:
                del m
                gc.collect()

    TR.run("S2.Remaining_8_checkpoints strict=True + exact FP32 Fourier sweep (15 total ckpts)", test_remaining_checkpoints_strict_fp32)

    # 2C. generate_batched_for_backbone edge cases (empty mol_items, expired deadline, mixed M=1/M=2)
    def test_generate_batched_edge_cases() -> None:
        from route2.denovo_disagreement_court_v152 import generate_batched_for_backbone

        ck_p = ROOT / "results/v153_denovo_search/E3/v153_search_out/E4_RANDSMILES_PAFT_Q65_winner_fp16.pt"
        model, tok, scaler, _, kind = load_any_b8_v153_checkpoint(ck_p, device=cpu)
        try:
            # 1) Empty mol_items
            out_empty = generate_batched_for_backbone(
                model, tok, kind, [], pack_spec_tensors, cpu, amp_ok=False,
                n_cons=2, n_mer=2, th_temp=None, batch_mols=4,
            )
            assert out_empty == {}
            # 2) Expired deadline -> returns empty immediately without crashing
            base_feat = np.asarray(scaler.median, dtype=np.float32).copy()
            mzs = np.array([77.0391, 91.0548, 105.0340, 119.0497, 135.0446], dtype=np.float32)
            its = np.array([0.3, 0.7, 1.0, 0.5, 0.2], dtype=np.float32)
            it1 = prep_single_spec({"feat": base_feat, "mz": mzs, "it": its}, scaler)[:4]
            mol_items = [{"mid": "M1", "single_items": [it1], "anchor_it": it1}]
            out_exp = generate_batched_for_backbone(
                model, tok, kind, mol_items, pack_spec_tensors, cpu, amp_ok=False,
                n_cons=2, n_mer=2, th_temp=None, batch_mols=4, deadline_ts=time.time() - 10.0,
            )
            assert out_exp == {}
        finally:
            del model
            gc.collect()

    TR.run("S2.generate_batched_for_backbone degenerate inputs (empty, expired deadline)", test_generate_batched_edge_cases)


# ==============================================================================
# SUITE 3: Builder Dry-Run Sanity (AST, SHA-256, Zlib Round-Trip, Compliance)
# ==============================================================================
def run_suite_3() -> None:
    print("\n================ SUITE 3: Builder Dry-Run & SHA-256/AST Sanity ================", flush=True)

    # 3.1 Parse AST of build_v153_finale_ladder.py and core v153/v152/lm modules
    def test_production_files_ast() -> None:
        files = [
            ROOT / "route2/build_v153_finale_ladder.py",
            ROOT / "route2/build_v152_finale_ladder.py",
            ROOT / "route2/denovo_disagreement_court_v153.py",
            ROOT / "route2/denovo_disagreement_court_v152.py",
            ROOT / "route2/v152_gen_v12_rrkm_scorer.py",
            ROOT / "route2/v152_cont_s1_meta_fusion.py",
            ROOT / "route2/v152_outsider_rescue_tiered.py",
            ROOT / "lm/b8_latent_commitment.py",
        ]
        for p in files:
            assert p.is_file(), f"Missing file: {p}"
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=str(p))

    TR.run("S3.1 AST parse of build_v153_finale_ladder.py & all v153/v152/lm modules", test_production_files_ast)

    # 3.2 make_cell_denovo_v153 AST & SHA-256 checks across all 5 arm configs + custom roster
    def test_make_cell_denovo_v153() -> None:
        from route2.build_v153_finale_ladder import make_cell_denovo_v153

        expected_shas = {
            "b8_latent_commitment.py": hashlib.sha256((ROOT / "lm/b8_latent_commitment.py").read_bytes()).hexdigest(),
            "denovo_disagreement_court_v152.py": hashlib.sha256((ROOT / "route2/denovo_disagreement_court_v152.py").read_bytes()).hexdigest(),
            "denovo_disagreement_court_v153.py": hashlib.sha256((ROOT / "route2/denovo_disagreement_court_v153.py").read_bytes()).hexdigest(),
            "v152_gen_v12_rrkm_scorer.py": hashlib.sha256((ROOT / "route2/v152_gen_v12_rrkm_scorer.py").read_bytes()).hexdigest(),
        }
        expected_gate_sha = hashlib.sha256((ROOT / "route2/v153_continuum_5fam_gate.npz").read_bytes()).hexdigest()

        sample_roster = [
            {"name": "E4_RAND_PAFT", "filename": "E4_RANDSMILES_PAFT_Q65_winner_fp16.pt", "n_cons": 12, "n_mer": 12},
            {"name": "E5_LATENT_T6", "filename": "E5_LATENT_DEEP_T6_MATCH_winner_fp16.pt", "n_cons": 10, "n_mer": 10, "eval_think_steps": 6},
            {"name": "E3_LOOP_AR", "filename": "E3_LOOP_DEC_ATTNRES_winner_fp16.pt", "n_cons": 10, "n_mer": 10},
            {"name": "E6_DISC_K8", "filename": "E6_DISC_JQ_BIGV_K8V128_winner_fp16.pt", "n_cons": 10, "n_mer": 10, "th_temp": 0.8},
            {"name": "P2_JGARL", "filename": "p2_grand_champion_joint_garl_fp16.pt", "n_cons": 10, "n_mer": 10, "th_temp": 0.8},
        ]

        arm_cfgs = [
            ("V153A", dict(allow_r1=False, min_select_pfail=0.35, max_insert_per_mol=1, max_mols_rerun=320, max_budget_s=1900.0, enable_v12_judge=True, backbone_roster=None)),
            ("V153B", dict(allow_r1=False, min_select_pfail=0.28, max_insert_per_mol=1, max_mols_rerun=380, max_budget_s=2100.0, enable_v12_judge=True, backbone_roster=sample_roster)),
            ("V153C", dict(allow_r1=True, r1_pfail_min=0.86, min_select_pfail=0.28, max_insert_per_mol=2, multi_insert_pfail_min=0.80, max_mols_rerun=380, max_budget_s=2100.0, enable_v12_judge=True, backbone_roster=sample_roster)),
            ("V153D", dict(allow_r1=False, min_select_pfail=0.30, max_insert_per_mol=2, multi_insert_pfail_min=0.82, max_mols_rerun=340, max_budget_s=1850.0, enable_v12_judge=True, backbone_roster=sample_roster)),
            ("V153E", dict(allow_r1=True, r1_pfail_min=0.85, min_select_pfail=0.28, max_insert_per_mol=2, multi_insert_pfail_min=0.78, max_mols_rerun=340, max_budget_s=1850.0, enable_v12_judge=True, backbone_roster=sample_roster)),
        ]

        for tag, kw in arm_cfgs:
            code = make_cell_denovo_v153(tag, **kw)
            tree = ast.parse(code, filename=f"make_cell_denovo_v153:{tag}")

            # Extract all _dn_install_verified(fname, sha, dsts) calls from AST
            found_shas: Dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_dn_install_verified":
                    assert len(node.args) == 3
                    fn_lit = ast.literal_eval(node.args[0])
                    sha_lit = ast.literal_eval(node.args[1])
                    found_shas[fn_lit] = sha_lit
            assert found_shas == expected_shas, f"[{tag}] Embedded SHA mismatch: {found_shas} vs {expected_shas}"
            assert expected_gate_sha in code, f"[{tag}] Missing/wrong gate npz SHA-256!"

            # Check banned tokens
            for bad in ("casmi26-extlib2", "casmi26-p2-clean-speclib", "CF5_V12R", "v12_veto_tau"):
                assert bad not in code, f"[{tag}] Banned token {bad} in generated cell!"

            # Check min_bb_expected matches roster length (or 4 when None)
            exp_min_bb = len(kw["backbone_roster"]) if kw["backbone_roster"] else 4
            assert f"len(_dn_aud.get('backbones_used') or []) >= {exp_min_bb}" in code, f"[{tag}] Bad min_bb assert!"

    TR.run("S3.2 make_cell_denovo_v153 AST & 5-file SHA-256 checks (V153A-E)", test_make_cell_denovo_v153)

    # 3.3 make_cell_v152_scorer (+ meta & stage_d) AST, zlib round-trip, & SHA-256 checks
    def test_make_cell_v152_helpers() -> None:
        from route2.build_v152_finale_ladder import (
            make_cell_stage_d_v152,
            make_cell_v152_meta,
            make_cell_v152_scorer,
        )

        def verify_packed_cell(cell_code: str, expected_path: Path, label: str) -> None:
            tree = ast.parse(cell_code, filename=label)
            # Locate b64decode(<str>) and sha256 comparison string in AST
            b64_lits = []
            sha_lits = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "b64decode":
                    b64_lits.append(ast.literal_eval(node.args[0]))
                if isinstance(node, ast.Compare) and len(node.comparators) == 1:
                    comp = node.comparators[0]
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, str) and len(comp.value) == 64:
                        sha_lits.append(comp.value)
            assert len(b64_lits) == 1, f"[{label}] Expected 1 b64decode literal, got {len(b64_lits)}"
            assert len(sha_lits) == 1, f"[{label}] Expected 1 64-hex SHA literal, got {len(sha_lits)}"

            raw_unpacked = zlib.decompress(base64.b64decode(b64_lits[0])).decode("utf-8")
            sha_unpacked = hashlib.sha256(raw_unpacked.encode("utf-8")).hexdigest()
            disk_raw = expected_path.read_text(encoding="utf-8")
            sha_disk = hashlib.sha256(disk_raw.encode("utf-8")).hexdigest()
            assert sha_unpacked == sha_lits[0] == sha_disk, (
                f"[{label}] SHA mismatch: unpacked={sha_unpacked}, embedded={sha_lits[0]}, disk={sha_disk}"
            )
            assert raw_unpacked == disk_raw, f"[{label}] Unpacked text differs from {expected_path}!"
            ast.parse(raw_unpacked, filename=f"{label}:unpacked")

        scorer_code = make_cell_v152_scorer("V153B", ckpt_mode="8avg")
        verify_packed_cell(scorer_code, ROOT / "route2/v152_gen_v12_rrkm_scorer.py", "make_cell_v152_scorer")
        assert "ckpt_mode='8avg'" in scorer_code
        assert "_v12_aud.get('n_models', 0) == 8" in scorer_code

        meta_code = make_cell_v152_meta("V153B", {"v12_mode": "neg_and_blind", "w_log_pos": 0.40, "w_log_neg": 0.90})
        verify_packed_cell(meta_code, ROOT / "route2/v152_cont_s1_meta_fusion.py", "make_cell_v152_meta")

        staged_code = make_cell_stage_d_v152("V153D", allow_r1_extreme=True, max_mols_rerun=400, max_rescues_cap=85)
        verify_packed_cell(staged_code, ROOT / "route2/v152_outsider_rescue_tiered.py", "make_cell_stage_d_v152")

    TR.run("S3.3 make_cell_v152_scorer/meta/stage_d AST, zlib round-trip & SHA-256 checks", test_make_cell_v152_helpers)

    # 3.4 In-memory full notebook assembly compliance dry-run (ZERO disk writes!)
    def test_in_memory_notebook_compliance() -> None:
        from route2.build_v148a_conts1_gold import (
            patch_cell7_runner_readonly_export,
            patch_cell41_export_swaps_and_b8_neg,
        )
        from route2.build_v152_finale_ladder import (
            _code_cell,
            make_cell_stage_d_v152,
            make_cell_v152_meta,
            make_cell_v152_scorer,
        )
        from route2.build_v153_finale_ladder import (
            V12_RRKM_DS,
            V145_DS,
            V146D_META,
            V146D_NB,
            V147_DS,
            V150_UNI_DS,
            V151_WISE_DS,
            V152_STEP_DS,
            V153_UNI_DS,
            make_cell_denovo_v153,
        )

        assert V146D_NB.is_file() and V146D_META.is_file(), "Base v146d template missing!"
        base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
        base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))

        # Simulate heaviest arm (v153e: scorer + meta + stage_d + denovo + proof) purely in memory!
        nb = copy.deepcopy(base_nb)
        nb.get("metadata", {}).pop("kaggle", None)
        nb["cells"][7]["source"] = patch_cell7_runner_readonly_export("".join(nb["cells"][7]["source"])).splitlines(keepends=True)
        nb["cells"][41]["source"] = patch_cell41_export_swaps_and_b8_neg("".join(nb["cells"][41]["source"])).splitlines(keepends=True)
        c_proof = copy.deepcopy(nb["cells"][44])
        extra = [
            _code_cell(make_cell_v152_scorer("V153E", ckpt_mode="8avg")),
            _code_cell(make_cell_v152_meta("V153E", {"v12_mode": "neg_and_blind", "enable_extreme_shield_unlock": True})),
            _code_cell(make_cell_stage_d_v152("V153E", allow_r1_extreme=True, max_mols_rerun=380, max_rescues_cap=80)),
            _code_cell(make_cell_denovo_v153("V153E", allow_r1=True, r1_pfail_min=0.85, max_insert_per_mol=2)),
            c_proof,
        ]
        nb["cells"] = nb["cells"][:42] + extra

        # Verify all code cells parse cleanly
        for idx, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                ast.parse("".join(c["source"]), filename=f"dryrun_v153e:cell_{idx}")

        # Verify Cell 18 119-row NIST filter intact
        tree18 = ast.parse("".join(nb["cells"][18]["source"]))
        b85_18 = next(
            ast.literal_eval(n.args[0])
            for n in ast.walk(tree18)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
        )
        raw18 = lzma.decompress(base64.b85decode(b85_18)).decode("utf-8")
        assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in raw18

        # Verify Cell 44 proof cell is LAST (after v153 De Novo!)
        last_src = "".join(nb["cells"][-1]["source"])
        assert "000-v66ag-proof.json" in last_src, "Proof cell is NOT the final cell!"

        # Verify notebook JSON size < 1024 KB
        serialized = json.dumps(nb, separators=(",", ":")).encode("utf-8")
        kb = len(serialized) / 1024.0
        assert kb < 1024.0, f"Heaviest arm v153e notebook exceeds 1024 KB: {kb:.1f} KB"

        # Verify Kaggle source count <= 25 and ms == 0
        ds = [
            d for d in base_meta["dataset_sources"]
            if d not in (V145_DS, V147_DS, V150_UNI_DS, V151_WISE_DS, V152_STEP_DS, V153_UNI_DS, V12_RRKM_DS)
        ] + [V150_UNI_DS, V153_UNI_DS]
        ks = list(base_meta.get("kernel_sources") or [])
        ms = list(base_meta.get("model_sources") or [])
        assert len(ms) == 0, f"ms != 0: {ms}"
        assert len(ds) + len(ks) + len(ms) <= 25, f"Total sources > 25: ds={len(ds)}, ks={len(ks)}, ms={len(ms)}"

        # Zero banned tokens
        full_txt = serialized.decode("utf-8")
        for bad in ("casmi26-extlib2", "casmi26-p2-clean-speclib", "CF5_V12R", "v12_veto_tau"):
            assert bad not in full_txt, f"Banned token {bad} found in dry-run notebook!"

        print(
            f"    [dryrun v153e] size={kb:.1f} KB (<1024 KB) | cells={len(nb['cells'])} | "
            f"ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)} (<=25)",
            flush=True,
        )

    TR.run("S3.4 In-memory heaviest-arm (v153e) compliance, AST, size & source-limit dry-run", test_in_memory_notebook_compliance)


# ==============================================================================
# SUITE 4: Dedicated Regression Tests for #13 & #14 Landed Fixes
# ==============================================================================
def run_suite_4() -> None:
    print("\n================ SUITE 4: #13 & #14 Fix Regression Tests ================", flush=True)
    cpu = torch.device("cpu")

    # S4.1 DiscreteThoughtBackbone8 +-inf/NaN thought logits at thought_temp=0.5
    def test_discrete_inf_nan_thought_logits() -> None:
        from lm.backbone8_eval_950 import pack_spec_tensors, prep_single_spec
        from route2.denovo_disagreement_court_v153 import load_any_b8_v153_checkpoint

        ckpt = ROOT / "results/v153_denovo_search/E6/E6_DISC_JQ_BIGV_K8V128_winner_fp16.pt"
        model, tok, scaler, _, kind = load_any_b8_v153_checkpoint(ckpt, device=cpu)
        assert kind == "discrete"
        try:
            base_feat = np.asarray(scaler.median, dtype=np.float32).copy()
            mzs = np.array([77.0391, 91.0548, 105.0340, 119.0497, 135.0446, 151.0395], dtype=np.float32)
            its = np.array([0.3, 0.6, 1.0, 0.5, 0.4, 0.2], dtype=np.float32)
            it1 = prep_single_spec({"feat": base_feat, "mz": mzs, "it": its}, scaler)[:4]
            feats2, mzs2, ints2, lens2 = pack_spec_tensors([it1, it1], cpu)
            feats4, mzs4, ints4, lens4 = pack_spec_tensors([it1, it1, it1, it1], cpu)

            dec = model.base.smiles_decoder
            orig_fwd_step = dec.forward_step
            th_s, th_e = model.thought_start_id, model.thought_end_id
            K = model.n_thought_steps

            def poisoned_forward_step(cur, pos, kv_caches, mem_pad=None, mem_kvs=None):
                lg = orig_fwd_step(cur, pos, kv_caches, mem_pad=mem_pad, mem_kvs=mem_kvs)
                if pos < K:
                    lg = lg.clone()
                    # Row 0: mixed +inf, -inf, NaN; Row 1: ALL NaN; Row 2: ALL -inf; Row 3+: ALL +inf
                    lg[0, th_s] = float("inf")
                    lg[0, th_s + 1] = float("-inf")
                    lg[0, th_s + 2] = float("nan")
                    if lg.shape[0] >= 2:
                        lg[1, th_s:th_e] = float("nan")
                    if lg.shape[0] >= 3:
                        lg[2, th_s:th_e] = float("-inf")
                    if lg.shape[0] >= 4:
                        lg[3:, th_s:th_e] = float("inf")
                return lg

            dec.forward_step = poisoned_forward_step
            try:
                # 1. sample_thoughts_from_mem with temperature=0.5
                mem, pad_m, eh, xl = type(model.base).encode_with_history(model.base, feats2, mzs2, ints2, lens2)
                z_ids = model.sample_thoughts_from_mem(mem, pad_m, eh, xl, num_thoughts=2, temperature=0.5)
                assert z_ids.shape == (4, K)
                assert int(z_ids.min()) >= th_s and int(z_ids.max()) < th_e

                # 2. generate with thought_temp=0.5 (B=2, num_samples=2 -> total_B=4 hits ALL 4 poison rows!)
                g = model.generate(feats2, mzs2, ints2, lens2, num_samples=2, max_len=6, temperature=0.85, thought_temp=0.5)
                assert g.shape[:2] == (2, 2) and int(g.min()) >= 0 and int(g.max()) < len(tok)

                # 3. generate_consensus with thought_temp=0.5 (B_mol=2, M_per_mol=2, num_samples=2 -> total_B=8!)
                gc_toks, gc_lp = model.generate_consensus(
                    feats4, mzs4, ints4, lens4, num_samples=2, M_per_mol=2, max_len=6, thought_temp=0.5
                )
                assert gc_toks.shape[:2] == (2, 2) and int(gc_toks.min()) >= 0 and int(gc_toks.max()) < len(tok)
                assert torch.isfinite(gc_lp).all()
            finally:
                dec.forward_step = orig_fwd_step
        finally:
            del model
            gc.collect()

    TR.run("S4.1 DiscreteThoughtBackbone8 +-inf/NaN thought logits at thought_temp=0.5", test_discrete_inf_nan_thought_logits)

    # S4.2 weakref zero-refcycle check under gc.disable() for LatentThinkingBackbone8 & LoopedAttnResEncoderHook
    def test_weakref_zero_refcycle() -> None:
        from lm.backbone8_eval_950 import pack_spec_tensors, prep_single_spec
        from route2.denovo_disagreement_court_v153 import load_any_b8_v153_checkpoint

        targets = [
            ("E5_latent_v2", ROOT / "results/v153_denovo_search/E5/v153_search_out/E5_LATENT_DEEP_T6_MATCH_winner_fp16.pt"),
            ("E3_loop_attnres", ROOT / "results/v153_denovo_search/E3/v153_search_out/E3_LOOP_DEC_ATTNRES_winner_fp16.pt"),
        ]

        def _exercise_and_drop(ck_path: Path):
            model, _tok, scaler, _ck, _kind = load_any_b8_v153_checkpoint(ck_path, device=cpu)
            base_feat = np.asarray(scaler.median, dtype=np.float32).copy()
            mzs = np.array([77.0391, 91.0548, 105.0340, 119.0497, 135.0446], dtype=np.float32)
            its = np.array([0.3, 0.6, 1.0, 0.5, 0.2], dtype=np.float32)
            it1 = prep_single_spec({"feat": base_feat, "mz": mzs, "it": its}, scaler)[:4]
            feats2, mzs2, ints2, lens2 = pack_spec_tensors([it1, it1], cpu)

            # Run both generate and generate_consensus -> must NOT leave encode_with_history in base.__dict__
            _ = model.generate(feats2[:1], mzs2[:1], ints2[:1], lens2[:1], num_samples=2, max_len=5, temperature=0.85)
            assert "encode_with_history" not in model.base.__dict__, "encode_with_history leaked into base.__dict__ after generate!"
            _ = model.generate_consensus(feats2, mzs2, ints2, lens2, num_samples=2, M_per_mol=2, max_len=5)
            assert "encode_with_history" not in model.base.__dict__, "encode_with_history leaked into base.__dict__ after generate_consensus!"

            # Verify pre-existing custom dict entry IS preserved cleanly
            sentinel = object()
            model.base.__dict__["encode_with_history"] = sentinel
            _ = model.generate(feats2[:1], mzs2[:1], ints2[:1], lens2[:1], num_samples=2, max_len=5, temperature=0.85)
            assert model.base.__dict__.get("encode_with_history") is sentinel, "Pre-existing encode_with_history not restored!"
            model.base.__dict__.pop("encode_with_history", None)

            wr_m = weakref.ref(model)
            wr_b = weakref.ref(model.base)
            return wr_m, wr_b

        for label, ck_path in targets:
            gc.collect()
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                wr_m, wr_b = _exercise_and_drop(ck_path)
                assert wr_m() is None, f"[{label}] model stayed alive under gc.disable() (refcycle!)!"
                assert wr_b() is None, f"[{label}] model.base stayed alive under gc.disable() (refcycle!)!"
            finally:
                if was_enabled:
                    gc.enable()
                gc.collect()

    TR.run("S4.2 weakref zero-refcycle check under gc.disable() (Latent & LoopedAttnRes)", test_weakref_zero_refcycle)

    # S4.3 LoopedAttnResEncoderHook .eval() enforcement + _refine_memory bfloat16 attn_mask cast
    def test_loop_attnres_eval_and_attn_mask_dtype() -> None:
        from lm.backbone8_eval_950 import pack_spec_tensors, prep_single_spec
        from route2.denovo_disagreement_court_v153 import load_any_b8_v153_checkpoint

        ckpt = ROOT / "results/v153_denovo_search/E3/v153_search_out/E3_LOOP_DEC_ATTNRES_winner_fp16.pt"
        model, _tok, scaler, _, kind = load_any_b8_v153_checkpoint(ckpt, device=cpu)
        assert kind == "loop_attnres"
        try:
            base_feat = np.asarray(scaler.median, dtype=np.float32).copy()
            mzs = np.array([77.0391, 91.0548, 105.0340, 119.0497, 135.0446], dtype=np.float32)
            its = np.array([0.3, 0.6, 1.0, 0.5, 0.2], dtype=np.float32)
            it1 = prep_single_spec({"feat": base_feat, "mz": mzs, "it": its}, scaler)[:4]
            feats2, mzs2, ints2, lens2 = pack_spec_tensors([it1, it1], cpu)

            model.train()
            assert model.training and model.drop.training
            _ = model.generate(feats2[:1], mzs2[:1], ints2[:1], lens2[:1], num_samples=2, max_len=5, temperature=0.85)
            assert (not model.training) and (not model.drop.training)

            model.train()
            assert model.training and model.drop.training
            _ = model.generate_consensus(feats2, mzs2, ints2, lens2, num_samples=2, M_per_mol=2, max_len=5)
            assert (not model.training) and (not model.drop.training)

            # Test _refine_memory under CPU bfloat16 autocast with non-None pad_mask
            B, S, D, L = 2, 10, model.d_model, 13
            mem = torch.randn(B, S, D, dtype=torch.float32)
            pad_mask = torch.zeros(B, S, dtype=torch.bool)
            pad_mask[:, -2:] = True
            enc_hist = torch.randn(B, S, L, D, dtype=torch.float32)
            with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                mem_out, hist_out, tot_delta = model._refine_memory(mem, pad_mask, enc_hist)
            assert mem_out.shape == (B, S, D) and torch.isfinite(mem_out).all()
            assert hist_out.shape == (B, S, L, D) and torch.isfinite(hist_out).all()
            assert torch.all(tot_delta[pad_mask] == 0.0)
        finally:
            del model
            gc.collect()

    TR.run("S4.3 LoopedAttnResEncoderHook .eval() enforcement & bfloat16 attn_mask cast", test_loop_attnres_eval_and_attn_mask_dtype)

    # S4.4 v152_gen_v12_rrkm_scorer: parse_stepped_ce, load_test_spectra_by_mid, SM>=8 BF16, try/finally VRAM
    def test_v12_rrkm_scorer_fixes() -> None:
        import pandas as pd
        import pyarrow.parquet as pq
        from route2 import v152_gen_v12_rrkm_scorer as v12s

        # 1. parse_stepped_ce regression tests
        ev, kn, st, sp = v12s.parse_stepped_ce("20-50")
        assert abs(ev - 35.0) < 1e-6 and kn == 1.0 and st == 1.0 and abs(sp - 30.0) < 1e-6, (ev, kn, st, sp)

        ev, kn, st, sp = v12s.parse_stepped_ce("10-20-40")
        assert abs(ev - 70.0 / 3.0) < 1e-6 and kn == 1.0 and st == 1.0 and abs(sp - 30.0) < 1e-6, (ev, kn, st, sp)

        assert v12s.parse_stepped_ce("-50") == (0.0, 0.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce(-50.0) == (0.0, 0.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce(40.0) == (40.0, 1.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce(None) == (0.0, 0.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce(float("nan")) == (0.0, 0.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce("nan") == (0.0, 0.0, 0.0, 0.0)
        assert v12s.parse_stepped_ce("") == (0.0, 0.0, 0.0, 0.0)
        ev, kn, st, sp = v12s.parse_stepped_ce([10, 20, 40])
        assert abs(ev - 70.0 / 3.0) < 1e-6 and st == 1.0 and abs(sp - 30.0) < 1e-6

        # 2. load_test_spectra_by_mid in-memory mock test (zero disk writes!)
        class _MockSchema:
            names = [
                "molecule_id", "precursor_mz", "adduct", "ionization_mode",
                "collision_energy_ev", "instrument_type", "ms2_mzs", "ms2_normalized_intensities",
            ]

        class _MockKit6:
            @staticmethod
            def array_value(x):
                return x

            @staticmethod
            def parse_pol(mode_s, ad_s):
                s = (mode_s or ad_s or "").lower()
                return -1.0 if ("neg" in s or s.endswith("-")) else 1.0

            @staticmethod
            def canonical_adduct(s):
                return s if s in ("[M+H]+", "[M-H]-", "[M+Na]+") else ""

            @staticmethod
            def adduct_to_index(ad):
                return {"[M+H]+": 1, "[M-H]-": 2, "[M+Na]+": 4}.get(ad, 0)

            @staticmethod
            def parse_instrument(s):
                return 1

        df_mock = pd.DataFrame([
            # Mismatched len(mzs)=5 vs len(its)=3, adduct=NaN on POS, stepped CE '20-50'
            dict(
                molecule_id="M_POS_NAN_AD", precursor_mz=250.123, adduct=np.nan, ionization_mode="positive",
                collision_energy_ev="20-50", instrument_type="QTOF",
                ms2_mzs=[55.0, 77.0, 91.0, 105.0, 119.0], ms2_normalized_intensities=[0.2, 0.5, 1.0],
            ),
            # String 'nan' adduct on NEG, stepped CE '10-20-40'
            dict(
                molecule_id="M_NEG_STR_NAN", precursor_mz=310.05, adduct="nan", ionization_mode="negative",
                collision_energy_ev="10-20-40", instrument_type="Orbitrap",
                ms2_mzs=[65.0, 89.0, 121.0], ms2_normalized_intensities=[0.4, 1.0, 0.3],
            ),
            # Bad precursor_mz rows (None, NaN, negative) -> must be skipped!
            dict(
                molecule_id="M_BAD_PREC", precursor_mz=None, adduct="[M+H]+", ionization_mode="positive",
                collision_energy_ev="20", instrument_type="QTOF",
                ms2_mzs=[55.0, 77.0], ms2_normalized_intensities=[0.5, 1.0],
            ),
            dict(
                molecule_id="M_BAD_PREC2", precursor_mz=float("nan"), adduct="[M+H]+", ionization_mode="positive",
                collision_energy_ev="20", instrument_type="QTOF",
                ms2_mzs=[55.0, 77.0], ms2_normalized_intensities=[0.5, 1.0],
            ),
            dict(
                molecule_id="M_BAD_PREC3", precursor_mz=-12.0, adduct="[M+H]+", ionization_mode="positive",
                collision_energy_ev="20", instrument_type="QTOF",
                ms2_mzs=[55.0, 77.0], ms2_normalized_intensities=[0.5, 1.0],
            ),
        ])

        with patch.object(pq, "read_schema", return_value=_MockSchema()), patch.object(pd, "read_parquet", return_value=df_mock):
            by_mid = v12s.load_test_spectra_by_mid("dummy.parquet", _MockKit6())

        assert "M_POS_NAN_AD" in by_mid and len(by_mid["M_POS_NAN_AD"]) == 1
        sp_pos = by_mid["M_POS_NAN_AD"][0]
        assert len(sp_pos["mz"]) == 3 and len(sp_pos["it"]) == 3
        assert sp_pos["ad"] == "[M+H]+" and sp_pos["aid"] == 1 and sp_pos["pol"] == 1
        assert abs(sp_pos["ce_ev"] - 35.0) < 1e-6 and sp_pos["ce_st"] == 1.0 and abs(sp_pos["ce_sp"] - 30.0) < 1e-6

        assert "M_NEG_STR_NAN" in by_mid and len(by_mid["M_NEG_STR_NAN"]) == 1
        sp_neg = by_mid["M_NEG_STR_NAN"][0]
        assert sp_neg["ad"] == "[M-H]-" and sp_neg["aid"] == 2 and sp_neg["pol"] == -1
        assert abs(sp_neg["ce_ev"] - 70.0 / 3.0) < 1e-6 and sp_neg["ce_st"] == 1.0

        assert "M_BAD_PREC" not in by_mid and "M_BAD_PREC2" not in by_mid and "M_BAD_PREC3" not in by_mid

        # 3. Verify SM>=8 BF16 guard & try/finally VRAM cleanup in source
        src = (ROOT / "route2/v152_gen_v12_rrkm_scorer.py").read_text(encoding="utf-8")
        assert "is_bf16_supported" not in src, "Old is_bf16_supported() still present in v152_gen_v12_rrkm_scorer.py!"
        assert "get_device_capability" in src and ">= 8" in src
        tree = ast.parse(src)
        shard_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_score_shard_on_device")
        assert any(isinstance(n, ast.Try) and n.finalbody for n in ast.walk(shard_fn)), (
            "_score_shard_on_device missing try/finally VRAM cleanup!"
        )

    TR.run("S4.4 v152_gen_v12_rrkm_scorer parse_stepped_ce, load_test_spectra_by_mid, SM>=8 & try/finally", test_v12_rrkm_scorer_fixes)

    # S4.5 weiszfeld_geometric_median exact convergence & ChemEmbedCache.get("") / None
    def test_weiszfeld_and_chem_embed_fixes() -> None:
        from route2.denovo_disagreement_court_v152 import ChemEmbedCache, weiszfeld_geometric_median

        cache = ChemEmbedCache()
        # ChemEmbedCache.get guards (#13 fix!)
        assert cache.get("") is None
        assert cache.get(None) is None  # type: ignore[arg-type]
        assert cache.get(12345) is None  # type: ignore[arg-type]
        assert cache.get("INVALID_SMILES((") is None

        v0 = cache.get("c1ccccc1")
        v1 = cache.get("CCCCCCCCCCCCO")
        assert v0 is not None and v1 is not None
        assert float(np.linalg.norm(v0 - v1)) > 0.5

        # Case A: Majority multiplicity at v0 ([v0, v0, v1]) -> converges to v0 within Weiszfeld's 1e-4 stop tol!
        med_maj = weiszfeld_geometric_median([v0, v0, v1], max_iter=50, eps=1e-5)
        assert med_maj is not None
        assert float(np.linalg.norm(med_maj - v0)) < 1e-4, f"Majority Weiszfeld did not converge to v0: dist={np.linalg.norm(med_maj - v0)}"

        # Case B: Trigger `dists < eps` directly on iteration 0 so `y = X[zero][0]` branch MUST assign y!
        # Construct 3 vectors whose normalized mean is within 5e-6 (< eps=1e-5) of x0, but != x0 by ~4e-6:
        x0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        x1 = np.array([1.0, 1.2e-5, 0.0], dtype=np.float32); x1 /= np.linalg.norm(x1)
        x2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        # Mean is ~[1, 4e-6, 0]; dist to x0 is ~4e-6 < 1e-5 -> triggers `if np.any(zero): y = X[zero][0]; break`!
        med_exact = weiszfeld_geometric_median([x0, x1, x2], max_iter=12, eps=1e-5)
        assert med_exact is not None
        assert np.allclose(med_exact, x0, atol=1e-7), (
            f"weiszfeld_geometric_median did not snap y to X[zero][0]! got={med_exact}, expected={x0}"
        )

    TR.run("S4.5 weiszfeld_geometric_median exact convergence & ChemEmbedCache.get('')/None", test_weiszfeld_and_chem_embed_fixes)

    # S4.6 analog_np SMARTS anchor priority ahead of 20+ dummy raw SMILES + [:28] cap
    def test_analog_np_smarts_anchor_priority() -> None:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        from route2.denovo_disagreement_court_v152 import _NP_BIOTRANSFORM_RULES, generate_1step_biotransform_analogs

        phenol = "c1ccc(O)cc1"
        anisole_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("COc1ccccc1")))
        phenol_mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(phenol)))

        # 1. Direct test of [:28] cap in generate_1step_biotransform_analogs: phenol at index 25 (behind 25 dummy anchors!)
        dummy_25 = [f"C{'C' * (i + 15)}" for i in range(25)]  # all heavy off-mass alkanes
        prods_25 = generate_1step_biotransform_analogs(dummy_25 + [phenol], anisole_mass, set(), ppm_tol=4.5, max_out=8)
        assert len(prods_25) >= 1, "Phenol at index 25 was truncated (cap [:28] not active!)!"

        # 2. Verify v153 anchor assembly prepends np_top_anchors BEFORE 30+ dummy raw SMILES
        src = (ROOT / "route2/denovo_disagreement_court_v153.py").read_text(encoding="utf-8")
        assert "bio_anchors = list(dict.fromkeys(np_top_anchors + raw_bio_match + raw_offmass_60))" in src, (
            "v153 SMARTS bio_anchors does not prepend np_top_anchors first!"
        )
        # Replicate exact v153 anchor priority with 30 dummy raw SMILES + phenol in np_anchor_index
        _BIO_DMS = tuple(dm for _, dm, _ in _NP_BIOTRANSFORM_RULES)
        np_anchor_index = [(phenol_mass, phenol)]
        raw_counts = Counter({f"C{'C' * (i + 10)}": 50 - i for i in range(30)})
        matched_np = [
            smi_a for mm_a, smi_a in np_anchor_index
            if any(abs((mm_a + dm) - anisole_mass) <= 0.008 for dm in _BIO_DMS)
        ]
        np_top_anchors = matched_np[:8]
        raw_bio_match, raw_offmass_60 = [], []
        tol_da = max(0.004, anisole_mass * 12e-6)
        for csmi, _cnt in raw_counts.most_common(48):
            m_obj = Chem.MolFromSmiles(csmi)
            mm_r = float(rdMolDescriptors.CalcExactMolWt(m_obj))
            if any(abs((mm_r + dm) - anisole_mass) <= 0.010 for dm in _BIO_DMS):
                raw_bio_match.append(csmi)
            elif tol_da < abs(mm_r - anisole_mass) <= 60.0:
                raw_offmass_60.append(csmi)
        bio_anchors = list(dict.fromkeys(np_top_anchors + raw_bio_match + raw_offmass_60))
        assert bio_anchors[0] == phenol, f"Expected analog_np phenol at index 0, got {bio_anchors[:3]}"
        prods = generate_1step_biotransform_analogs(bio_anchors, anisole_mass, set(), ppm_tol=4.5, max_out=8)
        assert len(prods) >= 1 and any(psmi == "COc1ccccc1" for psmi, _ in prods), f"Expected anisole in {prods}"

    TR.run("S4.6 analog_np SMARTS anchor priority ahead of 20+ dummy raw SMILES & [:28] cap", test_analog_np_smarts_anchor_priority)

    # S4.7 Stage-D protected_r1_mids blocking R1 overwrite + salt rejection + V12+RRKM finite @R1 + score handoff
    def test_stage_d_protected_r1_and_v12_r1_guards() -> None:
        import inspect
        from route2.build_v152_finale_ladder import make_cell_stage_d_v152
        from route2.build_v153_finale_ladder import make_cell_denovo_v153
        from route2.denovo_disagreement_court_v153 import (
            run_denovo_disagreement_court_v153,
            smooth_continuum_target_idx,
        )
        from route2.v152_outsider_rescue_tiered import _canon_ik14_mass as sd_canon

        # 1. Stage-D salt rejection
        assert sd_canon("CCO.O") is None, "Multi-fragment salt should be rejected!"
        assert sd_canon("[Na+].CC(=O)[O-]") is None, "Ionic salt should be rejected!"
        assert sd_canon("c1ccccc1O") is not None

        # 2. run_denovo_disagreement_court_v153 signature & protected_r1_mids behavior
        sig = inspect.signature(run_denovo_disagreement_court_v153)
        assert "protected_r1_mids" in sig.parameters, "protected_r1_mids missing from run_denovo_disagreement_court_v153!"

        protected_r1_set = {"MOL_STAGED_R1"}
        for mid, expected_idx in [("MOL_STAGED_R1", 1), ("MOL_UNPROTECTED", 0)]:
            allow_r1_mid = True and (mid not in protected_r1_set)
            t_idx = smooth_continuum_target_idx(
                p_fail=0.95, allow_r1=allow_r1_mid, r1_pfail_min=0.85,
                side2_converged=True, side2_extreme=True,
                strong_r1_dom=True, strong_r2_dom=True,
            )
            assert t_idx == expected_idx, f"mid={mid}: expected target_idx={expected_idx}, got {t_idx}"

        # 3. Verify v153 source enforces allow_r1_mid, finite V12+RRKM @R1, atomic os.replace write
        src_v153 = (ROOT / "route2/denovo_disagreement_court_v153.py").read_text(encoding="utf-8")
        assert "allow_r1_mid = bool(allow_r1) and (mid not in protected_r1_set)" in src_v153
        assert "allow_r1=allow_r1_mid" in src_v153
        assert "if not allow_r1_mid:\n                assert out_L[0] == L[0]" in src_v153
        assert "math.isfinite(v12_dv) and v12_dv >= req_r1_v12" in src_v153
        assert "math.isfinite(rr_dv) and rr_dv >= req_r1_rrkm" in src_v153
        assert "os.replace(" in src_v153

        # 4. Verify Stage-D cell -> v153 De Novo cell handoff wiring
        sd_cell = make_cell_stage_d_v152("V153E")
        dn_cell = make_cell_denovo_v153("V153E", allow_r1=True)
        assert "globals()['_V152_STAGED_R1_MIDS'] = _od_r1_mids" in sd_cell
        assert "_od_aud.pop('rescued_scores', None)" in sd_cell
        assert "_C2_E160_STATE" in sd_cell and "_V136_CELL36_STATE" in sd_cell and "_V151_V12_RRKM_SCORES" in sd_cell
        assert "protected_r1_mids=globals().get('_V152_STAGED_R1_MIDS')" in dn_cell
        # Verify Stage-D module uses atomic os.replace too
        src_sd = (ROOT / "route2/v152_outsider_rescue_tiered.py").read_text(encoding="utf-8")
        assert "os.replace(" in src_sd

    TR.run("S4.7 Stage-D protected_r1_mids R1 lock, salt rejection, V12 @R1 & handoff wiring", test_stage_d_protected_r1_and_v12_r1_guards)

    # S4.8 v153 NEG 155-token SMILES pre-filter & Cell 41 155-token SMILES pre-filter
    def test_neg_155_token_smiles_prefilter() -> None:
        from lm.s2s_train import SmilesTokenizer
        from route2.build_v148a_conts1_gold import patch_cell41_export_swaps_and_b8_neg
        from route2.build_v153_finale_ladder import V146D_NB

        tok = SmilesTokenizer()
        smi_ok_short = "c1ccccc1O"
        smi_ok_151 = "C" * 151
        smi_bad_155 = "C" * 155
        smi_bad_np_200 = "[C@H](O)" * 40  # 160 tokens!

        # Prove SmilesTokenizer.encode(..., max_len=152) passes at 151 and CRASHES at 155 & 160
        tin, tout = tok.encode(smi_ok_151, max_len=152)
        assert len(tin) == 152 and len(tout) == 152
        for bad_s in (smi_bad_155, smi_bad_np_200):
            raised = False
            try:
                tok.encode(bad_s, max_len=152)
            except AssertionError:
                raised = True
            assert raised, f"Expected AssertionError for len={len(tok.tokenize(bad_s))} SMILES!"

        # Verify Cell 41 patch regex matches SmilesTokenizer.REGEX_PATTERN and filters 155+ tokens!
        base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
        c41_patched = patch_cell41_export_swaps_and_b8_neg("".join(base_nb["cells"][41]["source"]))
        tree41 = ast.parse(c41_patched, filename="cell41_patched")
        re_pat = None
        for node in ast.walk(tree41):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "_b8_tok_re":
                if isinstance(node.value, ast.Call) and node.value.args:
                    re_pat = ast.literal_eval(node.value.args[0])
        assert re_pat == SmilesTokenizer.REGEX_PATTERN, f"Cell 41 regex mismatch: {re_pat!r} vs {SmilesTokenizer.REGEX_PATTERN!r}"
        rx = re.compile(re_pat)
        cands = [smi_ok_short, smi_ok_151, smi_bad_155, smi_bad_np_200, "C" * 601]
        kept_c41 = [t for t in cands if len(t) <= 600 and len(rx.findall(t)) <= 151]
        assert kept_c41 == [smi_ok_short, smi_ok_151], f"Cell 41 filter failed: {kept_c41}"

        # Verify v153 NEG Stage-3B pre-filter uses SmilesTokenizer().tokenize <= 151 + per-mol fallback
        src_v153 = (ROOT / "route2/denovo_disagreement_court_v153.py").read_text(encoding="utf-8")
        assert "0 < len(_neg_tok.tokenize(s)) <= 151" in src_v153
        kept_v153 = [s for s in cands + ["", None] if isinstance(s, str) and s and 0 < len(tok.tokenize(s)) <= 151]  # type: ignore[operator]
        assert kept_v153 == [smi_ok_short, smi_ok_151], f"v153 NEG filter failed: {kept_v153}"

    TR.run("S4.8 v153 NEG & Cell 41 155-token SMILES pre-filter prevents AssertionError", test_neg_155_token_smiles_prefilter)

    # S4.9 Full build_v153_finale_ladder.py 5-arm (v153a-e) in-memory dry-run WITH real v153_winning_roster.json!
    def test_full_5arm_builder_dryrun_with_real_roster() -> None:
        from route2.build_v148a_conts1_gold import (
            patch_cell7_runner_readonly_export,
            patch_cell41_export_swaps_and_b8_neg,
        )
        from route2.build_v152_finale_ladder import (
            _code_cell,
            make_cell_stage_d_v152,
            make_cell_v152_meta,
            make_cell_v152_scorer,
        )
        from route2.build_v153_finale_ladder import (
            V12_RRKM_DS,
            V145_DS,
            V146D_META,
            V146D_NB,
            V147_DS,
            V150_UNI_DS,
            V151_WISE_DS,
            V152_STEP_DS,
            V153_UNI_DS,
            _sanitize_backbone_roster,
            make_cell_denovo_v153,
        )

        roster_path = SCR / "v153_winning_roster.json"
        assert roster_path.is_file(), f"Missing {roster_path}"
        raw_roster = json.loads(roster_path.read_text(encoding="utf-8"))
        assert len(raw_roster) == 5 and any("ckpt_local" in x for x in raw_roster)

        sanitized = _sanitize_backbone_roster(raw_roster)
        assert sanitized is not None and len(sanitized) == 5
        assert "/Users/" not in json.dumps(sanitized) and "ckpt_local" not in json.dumps(sanitized)

        base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
        base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
        cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))
        c41_patched = patch_cell41_export_swaps_and_b8_neg("".join(base_nb["cells"][41]["source"]))

        base_meta_cfg = dict(
            stage_b_first=True, use_dualpol_fwn=True, use_parallax_shield=True,
            w_log_pos=0.40, w_log_neg=0.90, lib_guard=0.80, enable_open_r1=True,
            w_fw_pos_t1=0.42, w_fw_neg_t1=0.65, fg_t1=0.70, ag_t1=0.75,
            enable_tier2_unan=True, w_fw_pos_t2=0.85, fg_pos_t2=0.50,
            w_fw_neg_t2=1.45, fg_neg_t2=0.45, ag_t2=1.00,
            enable_extreme_shield_unlock=False, net_min=0.05,
            pos_r1_cap=160, neg_r1_cap=60, enable_cf_rescue=True, cf_cap=20,
        )
        cfg_a = dict(base_meta_cfg, v12_mode="none")
        cfg_b = dict(base_meta_cfg, v12_mode="neg_and_blind", w_fw_neg_t2=1.50)
        cfg_e = dict(cfg_b, enable_extreme_shield_unlock=True, ext_unlock_cap=15)

        arms = [
            ("V153A", False, cfg_a, False, None, dict(allow_r1=False, min_select_pfail=0.35, max_insert_per_mol=1, max_mols_rerun=320, max_budget_s=1900.0, enable_v12_judge=True, backbone_roster=raw_roster)),
            ("V153B", True, cfg_b, False, None, dict(allow_r1=False, min_select_pfail=0.28, max_insert_per_mol=1, max_mols_rerun=380, max_budget_s=2100.0, enable_v12_judge=True, backbone_roster=raw_roster)),
            ("V153C", True, cfg_b, False, None, dict(allow_r1=True, r1_pfail_min=0.86, min_select_pfail=0.28, max_insert_per_mol=2, multi_insert_pfail_min=0.80, max_mols_rerun=380, max_budget_s=2100.0, enable_v12_judge=True, backbone_roster=raw_roster)),
            ("V153D", True, cfg_b, True, dict(allow_r1_extreme=True, max_mols_rerun=400, max_rescues_cap=85), dict(allow_r1=False, min_select_pfail=0.30, max_insert_per_mol=2, multi_insert_pfail_min=0.82, max_mols_rerun=340, max_budget_s=1850.0, enable_v12_judge=True, backbone_roster=raw_roster)),
            ("V153E", True, cfg_e, True, dict(allow_r1_extreme=True, max_mols_rerun=380, max_rescues_cap=80), dict(allow_r1=True, r1_pfail_min=0.85, min_select_pfail=0.28, max_insert_per_mol=2, multi_insert_pfail_min=0.78, max_mols_rerun=340, max_budget_s=1850.0, enable_v12_judge=True, backbone_roster=raw_roster)),
        ]

        # Check builder Cell 0 docstrings have no stale 2-fam metrics
        b_src = (ROOT / "route2/build_v153_finale_ladder.py").read_text(encoding="utf-8")
        assert "0.8674" not in b_src and "95.5%" not in b_src, "Stale 2-family metrics remain in build_v153_finale_ladder.py!"
        assert "0.8705" in b_src and "0.7725" in b_src and "97.2%" in b_src

        ds = [
            d for d in base_meta["dataset_sources"]
            if d not in (V145_DS, V147_DS, V150_UNI_DS, V151_WISE_DS, V152_STEP_DS, V153_UNI_DS, V12_RRKM_DS)
        ] + [V150_UNI_DS, V153_UNI_DS]
        ks = list(base_meta.get("kernel_sources") or [])
        ms = list(base_meta.get("model_sources") or [])
        assert len(ms) == 0 and len(ds) == 24 and len(ks) == 1 and (len(ds) + len(ks) + len(ms) == 25)

        sizes = []
        for tag, use_v12, mcfg, use_sd, sd_kw, dn_kw in arms:
            nb = copy.deepcopy(base_nb)
            nb.get("metadata", {}).pop("kaggle", None)
            nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)
            nb["cells"][41]["source"] = c41_patched.splitlines(keepends=True)
            c_proof = copy.deepcopy(nb["cells"][44])
            extra = []
            if use_v12:
                extra.append(_code_cell(make_cell_v152_scorer(tag, ckpt_mode="8avg")))
            extra.append(_code_cell(make_cell_v152_meta(tag, mcfg)))
            if use_sd:
                extra.append(_code_cell(make_cell_stage_d_v152(tag, **(sd_kw or {}))))
            dn_code = make_cell_denovo_v153(tag, **dn_kw)
            # Verify unconditional v152_gen_v12_rrkm_scorer install + sys.path[0] + V12 smoke asserts
            assert "if not (_dn_root / 'v152_gen_v12_rrkm_scorer.py')" not in dn_code
            assert "_dn_install_verified('v152_gen_v12_rrkm_scorer.py'" in dn_code
            assert "_dn_sys.path[:] = ['/kaggle/working']" in dn_code
            assert "v12_judge_n_models" in dn_code and "v12_judge_err" in dn_code
            assert "str(_dn_v153_root)" in dn_code
            assert "/Users/" not in dn_code and "ckpt_local" not in dn_code
            extra.append(_code_cell(dn_code))
            extra.append(c_proof)
            nb["cells"] = nb["cells"][:42] + extra

            for idx, c in enumerate(nb["cells"]):
                if c["cell_type"] == "code":
                    ast.parse("".join(c["source"]), filename=f"{tag}:cell_{idx}")

            # Verify Cell 18 NIST filter & Cell 44 proof last
            tree18 = ast.parse("".join(nb["cells"][18]["source"]))
            b85_18 = next(
                ast.literal_eval(n.args[0])
                for n in ast.walk(tree18)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
            )
            raw18 = lzma.decompress(base64.b85decode(b85_18)).decode("utf-8")
            assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in raw18
            assert "000-v66ag-proof.json" in "".join(nb["cells"][-1]["source"])

            raw_bytes = json.dumps(nb, separators=(",", ":")).encode("utf-8")
            kb = len(raw_bytes) / 1024.0
            assert kb < 1024.0, f"[{tag}] Exceeds 1024 KB: {kb:.1f} KB"
            txt = raw_bytes.decode("utf-8")
            assert "/Users/" not in txt and "ckpt_local" not in txt
            for bad in ("casmi26-extlib2", "casmi26-p2-clean-speclib", "CF5_V12R", "v12_veto_tau"):
                assert bad not in txt, f"[{tag}] Banned token {bad}!"
            sizes.append(f"{tag}={kb:.1f}KB/{len(nb['cells'])}c")

        print(f"    [5-arm dryrun + real roster] {' | '.join(sizes)} | ds=24 ks=1 ms=0 tot=25", flush=True)

    TR.run("S4.9 Full 5-arm (v153a-e) builder dry-run with real v153_winning_roster.json", test_full_5arm_builder_dryrun_with_real_roster)


def main() -> int:
    t_start = time.time()
    run_suite_1()
    run_suite_2()
    run_suite_3()
    run_suite_4()

    dt = time.time() - t_start
    n_pass = len(TR.passed)
    n_fail = len(TR.failed)
    print(f"\n================ SUMMARY ({dt:.1f}s) ================", flush=True)
    print(f"PASSED: {n_pass} / {n_pass + n_fail}", flush=True)
    print(f"FAILED: {n_fail} / {n_pass + n_fail}", flush=True)
    if TR.failed:
        print("\nFAILURES:", flush=True)
        for nm, err in TR.failed:
            print(f"  - {nm}: {err}", flush=True)
    if TR.findings:
        print("\nEDGE-CASE FINDINGS / NOTES:", flush=True)
        for sev, nm, det in TR.findings:
            print(f"  - [{sev}] {nm}: {det}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
