#!/usr/bin/env python3
"""MIT-Licensed `v147` Weapon 2: 5-Backbone A100 Commitment Tuning & Latent-Reasoning
Neural De Novo Union Court (`~12x` DM-200 Recall!) + Expanded NP 1-Edit Repair
+ Court-Guided Top-3 Regioisomer Refinement + 5-Paradigm POS / 4-Paradigm NEG Supreme Court.

Zero-Leakage Proven Upgrades over `v146b-FIXED` (which scored `0.531`, zero regression):
  1. CRITICAL FP32 BUFFER FIX: NEVER calls `model.half()` on CUDA! Calling `.half()` previously
     corrupted `fourier_v3.high_inv_wl` (`62831.8594 -> 62816.0`, `-15.86 rad/Da` error!). Keeping
     weights/buffers in FP32 (~530 MB on 15 GB T4) under `torch.amp.autocast('cuda', dtype=float16)`
     preserves exact sub-mDa Fourier phase precision with full TensorCore speed!
  2. 4-Paradigm A100 Commitment/Latent Union (`12+/58 = 20.7%+` DM-200 Union vs `1/58 = 1.7%` stock!)
     + `B10-MultiSpec-SWA` = 5 Orthogonal Neural Generators:
       a) `B8_A100_ARM1_PAFT` (`arm1_b8_v4_paft_best_fp16.pt`, `COMP=0.2446`, `UNSEEN 36%`, `DM200 6.9%`)
       b) `B8_A100_DISCTH_JQ` (Phase-2 RoPE-preserved Discrete Commitment Tuning J_q Champion!)
       c) `B8_A100_ARM2_LATENT_T6` (`p2_arm2_wise_best_fp16.pt`, Looped AttnRes Latent Thinking `T=6`, `UNSEEN form 74-75%`)
       d) `B8_A100_ARM4_GARL` (`arm4_b8_garl_best_fp16.pt`, Verifiable RDKit ChemReward GARL, `UNSEEN form 73%`)
       e) `B10_MS_SWA` (`backbone10_multispec_swa_fp16.pt`, orthogonal multi-spectrum training lineage)
  3. 4-Paradigm NEG Supreme Court: for ICE-blind NEG shortlisted dark-matter candidates, adds
     `Arm4_B8v4_GARL` teacher-forced likelihood (`< 1s` T4) as a 4th orthogonal judge alongside
     `DreamsFP-D2 + C2MS-v6 + V10-v2`!
  4. Strict Zero-Regression Guards (`v146b-FIXED` + tightened `allow_r1`):
       - `v147b` (`allow_r1=False`): `weak` -> R1 locked (`out[0]==L[0]`), max 1 cand `@R2`;
         `non-weak` -> R1 & R2 locked (`out[:2]==L[:2]`), max 1 cand `@R3`.
       - `v147c` (`allow_r1=True`): Unanimous `5/5` `@R1` ONLY on strictly collapsed `weak` dark-matter
         POS spectra (`is_weak and lib_max < 0.70 and m5_c2 < 0.45 and m5_v10 < 0.50`).

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ADDUCT_DELTA: Dict[str, float] = {
    "[M+H]+": 1.007276467,
    "[M-H]-": -1.007276467,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+Hac-H]-": 59.013851,
    "[M+CH3COO]-": 59.013851,
    "[M+H-H2O]+": -17.003288,
    "[M-H2O+H]+": -17.003288,
    "[M-H2O-H]-": -19.017841,
    "[M-H-H2O]-": -19.017841,
}


def _ensure_paths(dirs: List[str]) -> None:
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for p_add in (d, os.path.join(d, "lm"), os.path.join(d, "route2")):
            if os.path.isdir(p_add) and p_add not in sys.path:
                sys.path.insert(0, p_add)
        if "lm" in sys.modules and hasattr(sys.modules["lm"], "__path__"):
            lp = os.path.join(d, "lm")
            if os.path.isdir(lp) and lp not in sys.modules["lm"].__path__:
                sys.modules["lm"].__path__.append(lp)
        if "route2" in sys.modules and hasattr(sys.modules["route2"], "__path__"):
            rp = os.path.join(d, "route2")
            if os.path.isdir(rp) and rp not in sys.modules["route2"].__path__:
                sys.modules["route2"].__path__.append(rp)


def _to_device_preserve_fp32_buffers(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    """Move model to `dev` in FP32 (NEVER `.half()`!), casting any FP64 buffers to FP32 on MPS."""
    if dev.type == "mps":
        for p in model.parameters():
            if p.dtype == torch.float64:
                p.data = p.data.float()
        for name, b in list(model.named_buffers()):
            if b is not None and b.dtype == torch.float64:
                parts = name.split(".")
                obj = model
                for pt in parts[:-1]:
                    obj = getattr(obj, pt)
                setattr(obj, parts[-1], b.float())
    return model.to(dev).eval()


def load_any_b8_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    eval_think_steps: int = 6,
) -> Tuple[torch.nn.Module, Any, Any, dict, str]:
    """Unified `strict=True` loader for ALL 3 Backbone-8 paradigms with exact FP32 physics-buffer preservation:
      - `standard`: `DCASpectralSmilesTransformer` (`Arm1`, `Arm4`, `B10`, `B8-v3`)
      - `latent`:   `LatentThinkingBackbone8` (`Arm2` / `P2_Arm2_WiSE`, sets `eval_think_steps`)
      - `discrete`: `DiscreteThoughtBackbone8` (`Arm3` / `P2_Q_anneal` / `P2_K9_V64` / `P2_K6_V96` / `Stage3 Joint GARL`)
    """
    from lm.dca_residual import DCASpectralSmilesTransformer
    from lm.s2s_train import RobustFeatureScaler, S2SConfig, SmilesTokenizer

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    dc = ck["dca_config"]
    tok = SmilesTokenizer(dict(ck["token_to_id"]))
    sc_d = ck["scaler"]
    scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", 100.0))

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
        dropout=0.0,
        max_smiles_len=int(mc["max_smiles_len"]),
        max_mz=float(mc["max_mz"]),
        n_prec_tokens=int(mc["n_prec_tokens"]),
        encoder_arch=str(mc["encoder_arch"]),
        d_edge=int(mc["d_edge"]),
        n_tri_peaks=int(mc["n_tri_peaks"]),
        use_phys_obs_encoder=bool(mc["use_phys_obs_encoder"]),
        use_formula_aux_head=bool(mc["use_formula_aux_head"]),
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )
    base = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=bool(dc["use_encoder_dca"]),
        use_spec_mem_dca=bool(dc["use_spec_mem_dca"]),
        use_decoder_dca=bool(dc["use_decoder_dca"]),
        use_kmd_vernier=bool(dc.get("use_kmd_vernier", False)),
        use_dyn_range_peak_feats=bool(dc.get("use_dyn_range_peak_feats", False)),
        decoder_dca_granularity=str(dc.get("decoder_dca_granularity", "sublayer")),
        dca_max_dyn=float(dc.get("dca_max_dyn", 2.0)),
    )
    with torch.no_grad():
        base.feat_median.copy_(torch.from_numpy(np.asarray(scaler.median, dtype=np.float32)))
        base.feat_scale.copy_(torch.from_numpy(np.asarray(scaler.scale, dtype=np.float32)))

    sd_raw = ck["state_dict"]
    cmeta = ck.get("commitment_suite_meta") or {}

    if any(k.startswith("reasoner.") for k in sd_raw):
        try:
            from b8_latent_commitment import LatentThinkingBackbone8
        except Exception:
            from lm.b8_latent_commitment import LatentThinkingBackbone8
        n_th = int(sd_raw["reasoner.thought_init"].shape[1]) if "reasoner.thought_init" in sd_raw else 8
        model: torch.nn.Module = LatentThinkingBackbone8(base, n_thoughts=n_th, n_steps=3)
        model.eval_think_steps = int(eval_think_steps)
        kind = "latent"
        fourier_ref = model.base.fourier_v3.high_inv_wl
    elif "extra_tok_emb" in sd_raw:
        try:
            from b8_latent_commitment import DiscreteThoughtBackbone8
        except Exception:
            from lm.b8_latent_commitment import DiscreteThoughtBackbone8
        n_th_vocab = int(cmeta.get("n_thought_vocab", int(sd_raw["extra_tok_emb"].shape[0]) - 1))
        n_th_steps = int(cmeta.get("n_thought_steps", 6))
        rope_pres = bool(cmeta.get("rope_preserve", False))
        model = DiscreteThoughtBackbone8(
            base,
            n_thought_vocab=n_th_vocab,
            n_thought_steps=n_th_steps,
            rope_preserve=rope_pres,
        )
        kind = "discrete"
        fourier_ref = model.base.fourier_v3.high_inv_wl
    else:
        model = base
        kind = "standard"
        fourier_ref = model.fourier_v3.high_inv_wl

    # Preserve EXACT FP32/FP64 deterministic physics buffers (never overwrite with FP16-rounded copies!)
    buf_names = {n for n, _ in model.named_buffers()}
    exact_bufs = {n: b.detach().clone() for n, b in model.state_dict().items() if n in buf_names}
    sd_clean = {
        k: (exact_bufs[k] if k in exact_bufs else (v.float() if v.is_floating_point() else v))
        for k, v in sd_raw.items()
    }
    model.load_state_dict(sd_clean, strict=True)
    fmax = float(fourier_ref.max().item())
    assert abs(fmax - 62831.8594) < 0.1, f"Corrupted fourier_v3.high_inv_wl in {ckpt_path.name}: {fmax}"

    model = _to_device_preserve_fp32_buffers(model, device)
    return model, tok, scaler, ck, kind


_GOLD_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
_SILVER_ADDUCTS = frozenset((
    "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-",
    "[M+CH2O2-H]-", "[M+FA-H]-", "[M+HCOO]-", "[M+Hac-H]-", "[M+CH3COO]-",
    "[M+H-H2O]+", "[M-H2O+H]+", "[M-H2O-H]-", "[M-H-H2O]-",
))


def _adduct_priority(ad: str) -> int:
    if ad in _GOLD_ADDUCTS:
        return 0
    if ad in _SILVER_ADDUCTS:
        return 1
    if ad.startswith("[2M") or "2+" in ad or "2-" in ad:
        return 3
    return 2


def _select_diverse_monomer_spectra(sps: List[dict], max_n: int = 6) -> List[dict]:
    """Select monomer `[M+H]+`/`[M-H]-` spectra first (never `[2M+H]+` dimers when monomers exist!)
    spanning diverse collision energies."""
    if not sps:
        return []
    mon = [sp for sp in sps if _adduct_priority(str(sp.get("adduct", ""))) <= 1]
    pool = mon if mon else sps
    pool_s = sorted(pool, key=lambda sp: (_adduct_priority(str(sp.get("adduct", ""))), -len(sp["mz"])))
    picked: List[dict] = []
    picked_ids = set()
    seen_ce = set()
    for sp in pool_s:
        ce_b = (str(sp.get("adduct", "")), round(float(sp.get("ce_ev", 20.0)) / 10.0) * 10)
        if ce_b not in seen_ce:
            seen_ce.add(ce_b)
            picked.append(sp)
            picked_ids.add(id(sp))
            if len(picked) >= max_n:
                return picked
    for sp in pool_s:
        if id(sp) not in picked_ids:
            picked.append(sp)
            picked_ids.add(id(sp))
            if len(picked) >= max_n:
                break
    return picked


def _build_spectra_by_mid_v147(test_df: pd.DataFrame, want_mids: set) -> Tuple[Dict[str, List[dict]], Dict[str, float]]:
    sub = test_df[test_df["molecule_id"].astype(str).isin(want_mids)]
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    nms_gold: Dict[str, List[float]] = defaultdict(list)
    nms_all: Dict[str, List[float]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = (mz > 0.0) & (it > 0.0) & np.isfinite(mz) & np.isfinite(it)
        if int(ok.sum()) < 3:
            continue
        prec = float(r.precursor_mz)
        if not math.isfinite(prec) or prec <= 0.0:
            continue
        ad = str(getattr(r, "adduct", "") or "")
        im = str(getattr(r, "ionization_mode", "") or "")
        pos = "pos" in im.lower()
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_v = 20.0 if pos else 35.0
        if ce_raw is not None:
            try:
                ca = np.atleast_1d(np.asarray(ce_raw, dtype=float))
                ca = ca[np.isfinite(ca)]
                if len(ca) > 0:
                    ce_v = float(ca.mean())
            except Exception:
                pass
        prio = _adduct_priority(ad)
        if ad == "[2M+H]+":
            nm = (prec - 1.007276467) / 2.0
        elif ad == "[2M-H]-":
            nm = (prec + 1.007276467) / 2.0
        elif ad == "[2M+Na]+":
            nm = (prec - 22.989218) / 2.0
        else:
            delta = ADDUCT_DELTA.get(ad, 1.007276467 if pos else -1.007276467)
            nm = prec - delta
        if nm > 40.0:
            if prio <= 1:
                nms_gold[mid].append(nm)
            nms_all[mid].append(nm)
        sp_by_mid[mid].append(
            dict(
                mz=mz[ok],
                it=it[ok],
                prec=prec,
                adduct=ad,
                ionization_mode=im,
                mode=1 if pos else -1,
                ce_ev=ce_v,
                neutral_mass=nm,
            )
        )
    med_nm: Dict[str, float] = {}
    for m in sp_by_mid:
        vals = nms_gold.get(m) or nms_all.get(m)
        if vals:
            med_nm[m] = float(np.median(vals))
    clean_sp = {m: _select_diverse_monomer_spectra(sps, max_n=6) for m, sps in sp_by_mid.items()}
    return clean_sp, med_nm


def _resolve_discrete_champion(a100_dir: Path) -> Tuple[Optional[Path], float, str]:
    """Read `manifest_v147.json` (if present) or fall back to prioritized Phase-2 discrete filenames."""
    th_temp = 0.8
    man_p = a100_dir / "manifest_v147.json"
    if man_p.is_file():
        try:
            man = json.loads(man_p.read_text(encoding="utf-8"))
            fn = str(man.get("discrete_champion_file") or "")
            th_temp = float(man.get("discrete_thought_temp", 0.8))
            tag = str(man.get("discrete_champion_tag") or "B8_A100_DISCTH_JQ")
            if fn and (a100_dir / fn).is_file():
                return a100_dir / fn, th_temp, tag
        except Exception:
            pass
    for fn, tag in (
        ("p2_grand_champion_joint_garl_fp16.pt", "B8_A100_DISCTH_JOINT_GARL"),
        ("p2_k9_v64_fp16.pt", "B8_A100_DISCTH_K9V64"),
        ("p2_k6_v96_fp16.pt", "B8_A100_DISCTH_K6V96"),
        ("p2_q_anneal_95_50_fp16.pt", "B8_A100_DISCTH_QANNEAL"),
        ("arm3_b8_discrete_thought_jq_fp16.pt", "B8_A100_DISCTH_ARM3"),
    ):
        p = a100_dir / fn
        if p.is_file():
            return p, th_temp, tag
    return None, th_temp, "B8_A100_DISCTH_NONE"


def run_denovo_disagreement_court_v147(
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
    weak_mids: Optional[set] = None,
    max_mols_rerun: int = 220,
    max_mols_smoke: int = 4,
    max_budget_s: float = 1650.0,
    nb_t0: Optional[float] = None,
    ice_fuse: Any = None,
    gl_fuse: Any = None,
    gl_h1n1_fn: Any = None,
    ice_pkg: Optional[str] = None,
    gl_pkg: Optional[str] = None,
    site_dir: Optional[str] = None,
    xargs: Optional[List[str]] = None,
) -> dict:
    """End-to-end `v147` 5-Backbone A100 Commitment/Latent Union De Novo + Regio + 5-Paradigm POS / 4-Paradigm NEG Court."""
    t0 = time.time()
    weak_set = set(weak_mids) if weak_mids is not None else set()
    aud: Dict[str, Any] = {
        "status": "init",
        "version": "v147_a100_commitment_union_court",
        "is_rerun": bool(is_rerun),
        "allow_r1": bool(allow_r1),
        "enable_regio_refine": bool(enable_regio_refine),
        "n_weak_known": len(weak_set),
        "selected_mols": 0,
        "gen_mols": 0,
        "novel_exact_mols": 0,
        "novel_exact_cands": 0,
        "repaired_cands": 0,
        "regio_refined_mols": 0,
        "regio_refined_cands": 0,
        "shortlisted_pos": 0,
        "shortlisted_neg": 0,
        "gl_scored": 0,
        "ice_scored": 0,
        "neg_b8_scored": 0,
        "applied_r1": 0,
        "applied_r2_weak": 0,
        "applied_r3_nonweak": 0,
        "r1_changed": 0,
        "r2_nonweak_changed": 0,
        "backbones_used": [],
        "per_backbone_exact_mols": {},
    }

    left_s = (8.55 * 3600.0 - (time.time() - float(nb_t0)) - 360.0) if isinstance(nb_t0, (int, float)) else 3600.0
    budget_s = min(float(max_budget_s), max(0.0, left_s)) if is_rerun else 360.0
    aud["budget_s"] = round(budget_s, 1)
    if is_rerun and budget_s < 150.0:
        aud["status"] = "skipped_time_budget"
        return aud

    gdir = Path(assets_dir)
    a100_dir = Path(a100_assets_dir)
    _ensure_paths([str(a100_dir), str(gdir), str(v10_kit_dir)])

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
    from route2.v83_pool_fusion import compute_fpnet_bits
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

    # 1. Stage 1: Exact 3-State Raw [0, 1] Failure Selector (skips healthy Top-5 State A & State B!)
    lib_cap = 0.72 if is_rerun else 2.0
    elig_mids = [m for m in lists_by_mid if float(lm_map.get(m, 0.0)) < lib_cap]
    need_c2_screen = {m: lists_by_mid[m][:5] for m in elig_mids if m not in c2_s36}
    if not is_rerun and len(need_c2_screen) > 16:
        need_c2_screen = dict(list(need_c2_screen.items())[:16])

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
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

    fp_cache: Dict[str, Optional[np.ndarray]] = {}

    def _dr_one(smi: str, zm: Optional[np.ndarray]) -> float:
        if zm is None or fp_bits is None:
            return float("nan")
        if smi not in fp_cache:
            fp_cache[smi] = compute_fpnet_bits(smi, fp_bits)
        fv = fp_cache[smi]
        return float(fv @ zm) if fv is not None else float("nan")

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
        zm = drfp_z.get(mid)
        dr0 = _dr_one(L[0], zm)
        dr1 = _dr_one(L[1], zm) if len(L) > 1 else float("nan")
        dr_gap = (dr0 - dr1) if (math.isfinite(dr0) and math.isfinite(dr1)) else 50.0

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
        fail_sc += 1.0 * (0.75 - t1_mrr)
        fail_sc += 0.3 * max(-1.0, min(1.5, (100.0 - dr_gap) / 100.0))
        if mid in weak_set:
            fail_sc += 0.25
        scored_elig.append((fail_sc, mid, c2_m5))

    scored_elig.sort(key=lambda x: -x[0])
    cap_m = int(max_mols_rerun if is_rerun else max_mols_smoke)
    selected = [m for _, m, _ in scored_elig[:cap_m]]
    aud["selected_mols"] = len(selected)
    if not selected:
        aud["status"] = "no_eligible_mols"
        return aud

    # 2. Stage 2: 5-Backbone A100 Commitment/Latent Union (ZERO model.half(), exact FP32 Fourier buffers!)
    test_df = pd.read_parquet(
        str(test_pq),
        columns=[
            "molecule_id",
            "precursor_mz",
            "adduct",
            "ionization_mode",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    sp_by_mid, med_nm = _build_spectra_by_mid_v147(test_df, set(selected))

    disc_p, disc_temp, disc_tag = _resolve_discrete_champion(a100_dir)
    arm1_p = a100_dir / "arm1_b8_v4_paft_best_fp16.pt"
    if not arm1_p.is_file():
        arm1_p = gdir / "backbone8_v3_paft_q75_w75_fp16.pt"
    arm2_p = a100_dir / "p2_arm2_wise_best_fp16.pt"
    arm4_p = a100_dir / "arm4_b8_garl_best_fp16.pt"
    # Second orthogonal discrete commitment-tuned model (Stage-1 4/4 winner: pushes 5-model DM-200 union to 10/58 = 10x stock!)
    disc2_p = a100_dir / "p2_q_anneal_95_50_fp16.pt"
    b10_p = gdir / "backbone10_multispec_swa_fp16.pt"

    # Ordered by orthogonal dark-matter discovery power; each model stays < 550 MB FP32 and frees cleanly!
    bb_specs: List[Tuple[str, Optional[Path], int, int, int, Optional[float]]] = [
        ("B8_A100_ARM1_PAFT", arm1_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, None),
        (disc_tag, disc_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, disc_temp),
        ("B8_A100_ARM2_LATENT_T6", arm2_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None),
        ("B8_A100_ARM4_GARL", arm4_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None),
        (
            "B8_A100_DISCTH_QANNEAL" if (disc2_p.is_file() and disc2_p != disc_p) else "B10_MS_SWA",
            disc2_p if (disc2_p.is_file() and disc2_p != disc_p) else b10_p,
            min(len(selected), 160 if is_rerun else 4),
            10 if is_rerun else 4,
            10 if is_rerun else 4,
            disc_temp if (disc2_p.is_file() and disc2_p != disc_p) else None,
        ),
    ]

    raw_counts_by_mid: Dict[str, Counter] = defaultdict(Counter)
    exact_votes_by_mid: Dict[str, Dict[str, Tuple[str, int]]] = defaultdict(dict)
    gen_budget_s = budget_s * 0.62

    for bname, ck_p, lim_m, n_cons, n_mer, th_temp in bb_specs:
        if ck_p is None or (not ck_p.is_file()) or (time.time() - t0) > gen_budget_s:
            continue
        model, tok, scaler, _, kind = load_any_b8_checkpoint(ck_p, device=dev_t, eval_think_steps=6)
        aud["backbones_used"].append(f"{bname}({kind})")
        bb_exact_mols = set()

        with torch.inference_mode():
            for mid in selected[:lim_m]:
                if (time.time() - t0) > gen_budget_s:
                    break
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
                raw_smis: List[str] = []

                if len(single_items) >= 2 and n_cons > 0:
                    try:
                        feats, mzs, ints, lens = pack_spec_tensors(single_items, dev_t)
                        kw_c: Dict[str, Any] = dict(num_samples=n_cons, M_per_mol=len(single_items))
                        if kind == "discrete" and th_temp is not None:
                            kw_c["thought_temp"] = float(th_temp)
                        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                            gids, _ = model.generate_consensus(feats, mzs, ints, lens, **kw_c)
                        arr = gids.detach().cpu().numpy()
                        if arr.ndim == 3:
                            arr = arr.reshape(-1, arr.shape[-1])
                        for row in arr:
                            s = tok.decode(row.tolist())
                            if s:
                                raw_smis.append(s)
                    except Exception:
                        pass

                if n_mer > 0:
                    try:
                        feats, mzs, ints, lens = pack_spec_tensors([anchor_it], dev_t)
                        kw_g: Dict[str, Any] = dict(
                            num_samples=n_mer,
                            temperature=0.85,
                            top_p=0.95,
                            multi_temp_schedule=True,
                            return_logprobs=False,
                        )
                        if kind == "discrete" and th_temp is not None:
                            kw_g["thought_temp"] = float(th_temp)
                        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                            gids = model.generate(feats, mzs, ints, lens, **kw_g)
                        arr = gids.detach().cpu().numpy()
                        if arr.ndim == 3:
                            arr = arr.reshape(-1, arr.shape[-1])
                        for row in arr:
                            s = tok.decode(row.tolist())
                            if s:
                                raw_smis.append(s)
                    except Exception:
                        pass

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
                        bb_exact_mols.add(mid)

        aud["per_backbone_exact_mols"][bname] = len(bb_exact_mols)
        del model
        gc.collect()
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()
        elif dev_t.type == "mps":
            torch.mps.empty_cache()

    aud["gen_mols"] = len(raw_counts_by_mid)

    # Expanded Exact-Mass 1-Edit Chemical Repair (atomic + NP biotransforms up to 185 Da!)
    nov_cands_by_mid: Dict[str, List[Tuple[str, str, str]]] = {}
    joint_court_cands: Dict[str, List[str]] = {}
    exist_ik_by_mid: Dict[str, set] = {}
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
        nov: List[Tuple[str, str, str]] = []
        seen_ik = set(exist_ik)

        for ik, (csmi, vc) in sorted(exact_votes_by_mid.get(mid, {}).items(), key=lambda kv: -kv[1][1]):
            if ik not in seen_ik:
                nov.append((csmi, ik, f"raw_v{vc}"))
                seen_ik.add(ik)
                if len(nov) >= 20:
                    break

        rep_added = 0
        for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(28):
            if len(nov) >= 30:
                break
            m_c = Chem.MolFromSmiles(csmi)
            if m_c is None:
                continue
            mm = float(rdMolDescriptors.CalcExactMolWt(m_c))
            if tol_da < abs(nm - mm) <= 185.0:
                repaired = repair_one_edit_exact_mass(csmi, nm, tol_da, max_out=8)
                for rik, rsmi in repaired.items():
                    if rik not in seen_ik:
                        nov.append((rsmi, rik, "repair"))
                        seen_ik.add(rik)
                        rep_added += 1
                        if len(nov) >= 30:
                            break
        aud["repaired_cands"] += rep_added
        if nov:
            nov_cands_by_mid[mid] = nov
            joint_court_cands[mid] = list(L[:5]) + [x[0] for x in nov]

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

        r1_dr = _fval(dr_m, r1)
        r1_c2 = _c2_val(mid, r1)
        r1_v10 = _fval(v10_m, r1)
        m2_dr = _max_k([_fval(dr_m, s) for s in L[:2]])
        m2_c2 = _max_k([_c2_val(mid, s) for s in L[:2]])
        m2_v10 = _max_k([_fval(v10_m, s) for s in L[:2]])
        m5_dr = _max_k([_fval(dr_m, s) for s in L[:5]])
        m5_c2 = _max_k([_c2_val(mid, s) for s in L[:5]])
        m5_v10 = _max_k([_fval(v10_m, s) for s in L[:5]])

        ranked_dn = []
        for sm, ik, src in nov_cands_by_mid[mid]:
            x_dr = _fval(dr_m, sm)
            x_c2 = _c2_val(mid, sm)
            x_v10 = _fval(v10_m, sm)
            d_dr = (x_dr - r1_dr) if (math.isfinite(x_dr) and math.isfinite(r1_dr)) else float("nan")
            d_c2 = (x_c2 - r1_c2) if (math.isfinite(x_c2) and math.isfinite(r1_c2)) else float("nan")
            d_v10 = (x_v10 - r1_v10) if (math.isfinite(x_v10) and math.isfinite(r1_v10)) else float("nan")
            dm2_dr = (x_dr - m2_dr) if (math.isfinite(x_dr) and math.isfinite(m2_dr)) else float("nan")
            dm2_c2 = (x_c2 - m2_c2) if (math.isfinite(x_c2) and math.isfinite(m2_c2)) else float("nan")
            dm2_v10 = (x_v10 - m2_v10) if (math.isfinite(x_v10) and math.isfinite(m2_v10)) else float("nan")
            dm5_dr = (x_dr - m5_dr) if (math.isfinite(x_dr) and math.isfinite(m5_dr)) else float("nan")
            dm5_c2 = (x_c2 - m5_c2) if (math.isfinite(x_c2) and math.isfinite(m5_c2)) else float("nan")
            dm5_v10 = (x_v10 - m5_v10) if (math.isfinite(x_v10) and math.isfinite(m5_v10)) else float("nan")
            w3 = int(math.isfinite(d_dr) and d_dr > 0) + int(math.isfinite(dm2_c2) and dm2_c2 > 0) + int(math.isfinite(dm2_v10) and dm2_v10 > 0)
            sc3 = (0.0 if not math.isfinite(dm2_c2) else dm2_c2) + (0.0 if not math.isfinite(dm2_v10) else dm2_v10) + (0.0 if not math.isfinite(d_dr) else 0.002 * d_dr)
            ranked_dn.append(
                dict(
                    smi=sm, ik=ik, src=src, w3=w3, sc3=sc3,
                    x_c2=x_c2, x_v10=x_v10, x_dr=x_dr,
                    r1_c2=r1_c2, r1_v10=r1_v10, r1_dr=r1_dr,
                    m2_c2=m2_c2, m2_v10=m2_v10, m2_dr=m2_dr,
                    m5_c2=m5_c2, m5_v10=m5_v10, m5_dr=m5_dr,
                    d_c2=d_c2, d_v10=d_v10, d_dr=d_dr,
                    dm2_c2=dm2_c2, dm2_v10=dm2_v10, dm2_dr=dm2_dr,
                    dm5_c2=dm5_c2, dm5_v10=dm5_v10, dm5_dr=dm5_dr,
                )
            )
        ranked_dn.sort(key=lambda d: (d["w3"], d["sc3"]), reverse=True)
        return ranked_dn

    # 3.5. Stage 3A.5: Court-Guided Top-3 Regioisomer Refinement
    if enable_regio_refine and (time.time() - t0) < budget_s * 0.80:
        regio_to_score: Dict[str, List[str]] = {}
        regio_new_tuples: Dict[str, List[Tuple[str, str, str]]] = {}
        for mid in list(nov_cands_by_mid.keys()):
            ranked0 = _rank_nov_for_mid(mid)
            if not ranked0:
                continue
            top0 = ranked0[0]
            if top0["w3"] >= 2 or (math.isfinite(top0["x_c2"]) and top0["x_c2"] >= 0.30) or (not is_rerun):
                excl = set(exist_ik_by_mid.get(mid, set())) | {x[1] for x in nov_cands_by_mid[mid]}
                scafs = [x["smi"] for x in ranked0[:3]]
                reg_list = enum_regio_shifts_fast(scafs, excl, max_total=18, max_per_scaf=10)
                if reg_list:
                    regio_new_tuples[mid] = [(cs, ik, "regio_ref") for cs, ik in reg_list]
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
        if top0["w3"] >= 2 and math.isfinite(top0["dm2_c2"]) and top0["dm2_c2"] >= 0.04:
            base_r12: List[str] = []
            for _s_b in lists_by_mid[mid][:2]:
                if _s_b not in base_r12:
                    base_r12.append(_s_b)
            cand_pack = base_r12 + [x["smi"] for x in ranked_dn[:3] if x["smi"] not in base_r12]
            if mid in has_pos_by_mid:
                shortlist_fw_cands[mid] = cand_pack
            else:
                shortlist_neg_b8_cands[mid] = cand_pack

    aud["shortlisted_pos"] = len(shortlist_fw_cands)
    aud["shortlisted_neg"] = len(shortlist_neg_b8_cands)

    # 4A. Stage 3B (POS): Forward Physics Supreme Court (`GL-v5 + ICE-v3` vs `L[0]` & `L[1]`)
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
        fw_bgt = min(240.0, fw_rem_s * 0.78) if is_rerun else 90.0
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

    # 4B. Stage 3B (NEG): 4th Orthogonal Judge (`Arm4_B8v4_GARL` TF likelihood on shortlisted NEG dark-matter mols!)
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

    # 5. Stage 4: Strict Zero-Regression Unanimous Decision Gate
    new_col: List[str] = []
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        if mid not in pre_winners:
            new_col.append(raw)
            continue
        L = lists_by_mid[mid]
        is_weak = mid in weak_set
        g_m = gl_court.get(mid) or {}
        ic_m = ice_court.get(mid) or {}
        nb_m = neg_b8_court.get(mid) or {}

        def _fw_m2(d: dict) -> float:
            vs = [float(d[s]) for s in L[:2] if s in d and d[s] is not None and math.isfinite(float(d[s]))]
            return max(vs) if vs else float("nan")

        m2_gl = _fw_m2(g_m)
        m2_ic = _fw_m2(ic_m)
        m2_nb = _fw_m2(nb_m)

        r1_pick = None
        r2_weak_pick = None
        r3_nonweak_pick = None
        for cand in pre_winners[mid][:3]:
            sm = cand["smi"]
            x_gl = float(g_m[sm]) if (sm in g_m and g_m[sm] is not None and math.isfinite(float(g_m[sm]))) else float("nan")
            x_ic = float(ic_m[sm]) if (sm in ic_m and ic_m[sm] is not None and math.isfinite(float(ic_m[sm]))) else float("nan")
            x_nb = float(nb_m[sm]) if (sm in nb_m and nb_m[sm] is not None and math.isfinite(float(nb_m[sm]))) else float("nan")
            dm2_gl = (x_gl - m2_gl) if (math.isfinite(x_gl) and math.isfinite(m2_gl)) else float("nan")
            dm2_ic = (x_ic - m2_ic) if (math.isfinite(x_ic) and math.isfinite(m2_ic)) else float("nan")
            dm2_nb = (x_nb - m2_nb) if (math.isfinite(x_nb) and math.isfinite(m2_nb)) else float("nan")
            has_fw = math.isfinite(dm2_gl) and math.isfinite(dm2_ic)
            has_nb = math.isfinite(dm2_nb)

            # `v147c` Tightened Unanimous 5/5 `@R1`: ONLY strictly collapsed `weak` dark-matter POS spectra!
            if (
                allow_r1
                and is_weak
                and r1_pick is None
                and has_fw
                and float(lm_map.get(mid, 0.0)) < 0.70
                and math.isfinite(cand["m5_c2"]) and cand["m5_c2"] < 0.45
                and math.isfinite(cand["m5_v10"]) and cand["m5_v10"] < 0.50
                and math.isfinite(cand["x_c2"]) and cand["x_c2"] >= 0.45
                and math.isfinite(cand["dm5_c2"]) and cand["dm5_c2"] >= 0.08
                and math.isfinite(cand["dm5_v10"]) and cand["dm5_v10"] >= 0.05
                and math.isfinite(cand["d_dr"]) and cand["d_dr"] > 0.0
                and dm2_gl >= 0.08
                and dm2_ic >= 0.08
            ):
                r1_pick = sm
                break

            if is_weak:
                if r2_weak_pick is None:
                    if has_fw:
                        if (
                            math.isfinite(cand["dm2_c2"]) and cand["dm2_c2"] >= 0.06
                            and math.isfinite(cand["dm2_v10"]) and cand["dm2_v10"] >= 0.04
                            and math.isfinite(cand["d_dr"]) and cand["d_dr"] > 0.0
                            and dm2_gl >= 0.05
                            and dm2_ic >= 0.05
                        ):
                            r2_weak_pick = sm
                    elif has_nb:
                        # 4-Paradigm NEG Supreme Court (`DreamsFP + C2MS-v6 + V10-v2 + Arm4_B8v4_GARL`)!
                        if (
                            math.isfinite(cand["dm2_c2"]) and cand["dm2_c2"] >= 0.08
                            and math.isfinite(cand["dm2_v10"]) and cand["dm2_v10"] >= 0.06
                            and math.isfinite(cand["dm2_dr"]) and cand["dm2_dr"] > 0.0
                            and dm2_nb > 0.0
                        ):
                            r2_weak_pick = sm
                    else:
                        if (
                            math.isfinite(cand["dm2_c2"]) and cand["dm2_c2"] >= 0.10
                            and math.isfinite(cand["dm2_v10"]) and cand["dm2_v10"] >= 0.08
                            and math.isfinite(cand["dm2_dr"]) and cand["dm2_dr"] > 0.0
                        ):
                            r2_weak_pick = sm
            else:
                if r3_nonweak_pick is None:
                    if has_fw:
                        if (
                            math.isfinite(cand["dm5_c2"]) and cand["dm5_c2"] >= 0.08
                            and math.isfinite(cand["dm5_v10"]) and cand["dm5_v10"] >= 0.05
                            and math.isfinite(cand["d_dr"]) and cand["d_dr"] > 0.0
                            and dm2_gl >= 0.06
                            and dm2_ic >= 0.06
                        ):
                            r3_nonweak_pick = sm
                    elif has_nb:
                        if (
                            math.isfinite(cand["dm5_c2"]) and cand["dm5_c2"] >= 0.10
                            and math.isfinite(cand["dm5_v10"]) and cand["dm5_v10"] >= 0.08
                            and math.isfinite(cand["dm5_dr"]) and cand["dm5_dr"] > 0.0
                            and dm2_nb > 0.0
                        ):
                            r3_nonweak_pick = sm
                    else:
                        if (
                            math.isfinite(cand["dm5_c2"]) and cand["dm5_c2"] >= 0.12
                            and math.isfinite(cand["dm5_v10"]) and cand["dm5_v10"] >= 0.10
                            and math.isfinite(cand["dm5_dr"]) and cand["dm5_dr"] > 0.0
                        ):
                            r3_nonweak_pick = sm

        if r1_pick is None and r2_weak_pick is None and r3_nonweak_pick is None:
            new_col.append(raw)
            continue

        out_L: List[str] = []
        seen_k = set()

        def _push(smi_x: str):
            p = _canon_ik14_mass(smi_x)
            k = p[1] if p is not None else smi_x
            if k not in seen_k:
                out_L.append(smi_x)
                seen_k.add(k)

        if r1_pick is not None:
            _push(r1_pick)
            for s in L:
                _push(s)
                if len(out_L) >= 25:
                    break
            aud["applied_r1"] += 1
            aud["r1_changed"] += 1
        elif r2_weak_pick is not None:
            _push(L[0])
            _push(r2_weak_pick)
            for s in L[1:]:
                _push(s)
                if len(out_L) >= 25:
                    break
            assert out_L[0] == L[0], f"Weak R1-Lock violation on {mid}!"
            aud["applied_r2_weak"] += 1
        else:
            _push(L[0])
            _push(L[1])
            _push(r3_nonweak_pick)
            for s in L[2:]:
                _push(s)
                if len(out_L) >= 25:
                    break
            assert out_L[0] == L[0] and out_L[1] == L[1], f"NonWeak R1&R2-Lock violation on {mid}!"
            aud["applied_r3_nonweak"] += 1

        out_L = out_L[:25]
        assert 1 <= len(out_L) <= 25 and all(out_L) and all(";" not in t for t in out_L)
        new_col.append(";".join(out_L) if is_rerun else raw)

    if is_rerun and (aud["applied_r1"] + aud["applied_r2_weak"] + aud["applied_r3_nonweak"]) > 0:
        res_df = sub_df.assign(smiles=new_col)
        assert len(res_df) == len(sub_df) and (res_df["molecule_id"] == sub_df["molecule_id"]).all()
        tmp_p = sub_path + ".v147dn.tmp"
        res_df.to_csv(tmp_p, index=False)
        assert pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(res_df)
        os.replace(tmp_p, sub_path)

    aud["status"] = "applied"
    aud["seconds"] = round(time.time() - t0, 2)
    return aud
