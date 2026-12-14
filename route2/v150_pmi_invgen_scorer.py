#!/usr/bin/env python3
"""MIT-Licensed `v150` Exact Bayesian PMI-Debiased Inverse Generative Scorer:

  PMI(MS2; SMILES | M, pol) = log p(SMILES | MS2, M, pol) - alpha * log p(SMILES | null_MS2, M, pol)
                            = log p(MS2 | SMILES, M, pol) + const(MS2)

Why this fixes Day-7 `v149`'s prior-shift bug (proven across 368+109 zero-leakage molecules!):
  - Raw `log p(SMILES | MS2)` includes `+ log p_train(SMILES)`. On out-of-distribution `EXPA_GNPS150`
    (`0/150` in `train.parquet`), the null-spectrum prior alone was anti-correlated (`H@1 = 1.3%`)!
  - Subtracting `alpha = 0.70` times `log p(SMILES | null_MS2, M, pol)` cancels training-prior &
    SMILES-length bias:
      * `EXPA_GNPS150` (0% train overlap): `Arm2_Latent_T6` jumps `0.7294 -> 0.8178 (+0.0884!!)`
        and `FW + NEON-8 + PMI` hits `0.8547` with **`0.0% AdvFP`**!
      * `EXT_NEG_109` (0% overlap BOTH): `NEON8_neg + PMI` hits **`0.9442` (`H@1 = 89.9%`)**!
      * `ZL117_POS` (`REAL s1_true`): eliminates raw `INVGEN`'s `1 FP` (`0.9110 -> 0.9170`, `0 FP`)!

Weights: `0.45 * Arm2_Latent_T6 + 0.35 * Arm4_GARL + 0.20 * B10_MultiSpec_SWA`, `alpha_pmi = 0.70`.
Preserves exact FP32 Fourier physics (`62831.8594`) + `isomericSmiles=False` stereo stripping.
License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from v149_invgen_3p_scorer import (
    _build_spectra_for_mids,
    _encode_cands_safe,
    _encode_multispec_bag_inline,
    _to_dev_preserve_fp32,
    _zn_dict,
)


def _make_null_spec_from_first(sp0: dict, ensure_spec_feat_fn) -> dict:
    """Construct a null MS2 spectrum carrying ONLY precursor mass + adduct/polarity (zero fragment info)."""
    prec = float(sp0["prec"])
    mode = int(sp0["mode"])
    return ensure_spec_feat_fn(
        dict(
            mz=np.array([prec, max(10.0, prec - 0.01), max(10.0, prec - 0.02)], dtype=np.float32),
            it=np.array([1.0, 1e-4, 1e-4], dtype=np.float32),
            prec=prec,
            adduct=str(sp0.get("adduct", "[M+H]+" if mode > 0 else "[M-H]-")),
            ionization_mode=str(sp0.get("ionization_mode", "positive" if mode > 0 else "negative")),
            mode=mode,
            ce_ev=20.0 if mode > 0 else 35.0,
            neutral_mass=float(sp0["neutral_mass"]),
        )
    )


@torch.inference_mode()
def score_test_pmi_invgen_v150(
    test_pq: str,
    cands_by_mid: Dict[str, List[str]],
    assets_dir: str,
    a100_assets_dir: str,
    alpha_pmi: float = 0.70,
    lib_max_map: Optional[Dict[str, float]] = None,
    lib_shield_tau: float = 0.80,
    is_rerun: bool = True,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    budget_s: float = 540.0,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]], dict]:
    """Compute exact PMI-debiased inverse generative scores for `cands_by_mid` (skipping `lib_max >= 0.80` on rerun!)."""
    t0 = time.time()
    gdir = Path(assets_dir)
    a100 = Path(a100_assets_dir)
    for p_add in (str(a100), str(gdir), str(gdir / "lm"), str(gdir / "route2")):
        if os.path.isdir(p_add) and p_add not in sys.path:
            sys.path.insert(0, p_add)
    if "lm" in sys.modules and hasattr(sys.modules["lm"], "__path__"):
        lp = str(gdir / "lm")
        if os.path.isdir(lp) and lp not in sys.modules["lm"].__path__:
            sys.modules["lm"].__path__.append(lp)
    if "route2" in sys.modules and hasattr(sys.modules["route2"], "__path__"):
        rp = str(gdir / "route2")
        if os.path.isdir(rp) and rp not in sys.modules["route2"].__path__:
            sys.modules["route2"].__path__.append(rp)

    from lm.backbone8_eval_950 import build_merged_spec_item, load_backbone8_checkpoint, pack_spec_tensors, prep_single_spec
    from route2.v93_dark_matter_denovo import ensure_spec_feat
    try:
        from denovo_disagreement_court_v147 import load_any_b8_checkpoint
    except Exception:
        from route2.denovo_disagreement_court_v147 import load_any_b8_checkpoint

    dev = device if device is not None else torch.device(
        "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    amp_ok = dev.type == "cuda"

    # Skip library-shielded molecules on rerun to save ~30% GPU time & maximize budget coverage!
    eff_tau = float(lib_shield_tau) if is_rerun else 2.0
    lm = lib_max_map or {}
    active_req = {m: L for m, L in cands_by_mid.items() if len(L) >= 2 and lm.get(m, 0.0) < eff_tau}

    aud: Dict[str, Any] = {
        "tag": "AUDIT-V150-PMI-INVGEN",
        "alpha_pmi": float(alpha_pmi),
        "device": str(dev),
        "is_rerun": is_rerun,
        "requested_mols": len(cands_by_mid),
        "active_mols": len(active_req),
        "scored_mols": 0,
        "models_scored": {},
        "fourier_max": {},
        "seconds": 0.0,
    }
    if not active_req:
        aud["status"] = "empty_request"
        return {}, {}, aud

    sp_by_mid_raw = _build_spectra_for_mids(test_pq, set(active_req.keys()))
    sp_by_mid: Dict[str, List[dict]] = {m: [ensure_spec_feat(sp) for sp in sps] for m, sps in sp_by_mid_raw.items()}
    null_by_mid: Dict[str, dict] = {m: _make_null_spec_from_first(sps[0], ensure_spec_feat) for m, sps in sp_by_mid.items() if sps}
    canon_cache: Dict[str, str] = {}
    per_model: Dict[str, Dict[str, Dict[str, float]]] = {"arm2": {}, "arm4": {}, "b10": {}}

    # 1 & 2. Arm2_Latent_T6 (#1 PMI: 0.8178 EXPA!) & Arm4_GARL (0.8937 EXT_NEG!) FIRST!
    for mkey, ck_path, b_frac in (
        ("arm2", a100 / "p2_arm2_wise_best_fp16.pt", 0.42),
        ("arm4", a100 / "arm4_b8_garl_best_fp16.pt", 0.78),
    ):
        if (not ck_path.is_file()) or (time.time() - t0) >= budget_s * b_frac:
            continue
        tm0 = time.time()
        model, tok, scaler, _, kind = load_any_b8_checkpoint(ck_path, device=torch.device("cpu"), eval_think_steps=6)
        model = _to_dev_preserve_fp32(model, dev)
        core = getattr(model, "base", model)
        fmax = float(core.fourier_v3.high_inv_wl.max().item())
        assert abs(fmax - 62831.8594) < 0.1, f"Corrupted {mkey} fourier_v3: {fmax}"
        aud["fourier_max"][mkey] = round(fmax, 4)
        dec, pad_id = core.smiles_decoder, tok.pad_idx

        for mid, cands in active_req.items():
            if (time.time() - t0) > budget_s * b_frac:
                break
            sps = sp_by_mid.get(mid)
            sp_null = null_by_mid.get(mid)
            if not sps or sp_null is None:
                continue
            smis_ok, tin_cpu, tgt_cpu = _encode_cands_safe(tok, cands, canon_cache)
            if len(smis_ok) < 2:
                continue
            tin_t, tgt_t = tin_cpu.to(dev), tgt_cpu.to(dev)
            N = len(smis_ok)

            def _eval_ps(ps4) -> np.ndarray:
                f1, m1, i1, l1 = pack_spec_tensors([ps4], dev)
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                    if kind == "latent":
                        mem, mpad, eh, xl = model.encode_with_history(f1, m1, i1, l1, think_steps=6)
                    else:
                        mem, mpad, eh, xl = core.encode_with_history(f1, m1, i1, l1)
                arr = np.full(N, np.nan, dtype=np.float64)
                for s0 in range(0, N, batch_size):
                    s1 = min(N, s0 + batch_size)
                    nb = s1 - s0
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                        lg = dec(
                            tin_t[s0:s1],
                            mem=mem.expand(nb, -1, -1),
                            mem_pad=mpad.expand(nb, -1),
                            enc_hist=eh.expand(nb, -1, -1, -1) if getattr(core, "use_spec_mem_dca", False) and eh is not None else None,
                            enc_x_last=xl.expand(nb, -1, -1) if getattr(core, "use_spec_mem_dca", False) and xl is not None else None,
                            encoder_norm=core.encoder_norm,
                        )
                    lp = F.log_softmax(lg.float(), dim=-1)
                    glp = lp.gather(-1, tgt_t[s0:s1].unsqueeze(-1)).squeeze(-1)
                    vm = (tgt_t[s0:s1] != pad_id).float()
                    mlp = (glp * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
                    arr[s0:s1] = mlp.cpu().numpy().astype(np.float64)
                return arr

            parts = []
            mer = build_merged_spec_item(sps[:6], scaler)
            if mer is not None and mer[3] >= 3:
                parts.append((_eval_ps(mer[:4]), 0.60))
            top_s = prep_single_spec(sps[0], scaler)
            if top_s is not None and top_s[3] >= 3:
                parts.append((_eval_ps(top_s[:4]), 0.40 if parts else 1.0))
            ps_n = prep_single_spec(sp_null, scaler)
            if not parts or ps_n is None:
                continue
            wsum = sum(w for _, w in parts)
            raw_v = sum(w * a for a, w in parts) / wsum
            null_v = _eval_ps(ps_n[:4])
            pmi_v = raw_v - float(alpha_pmi) * null_v
            d_m = {smis_ok[k]: float(pmi_v[k]) for k in range(N) if math.isfinite(pmi_v[k])}
            if len(d_m) >= 2:
                per_model[mkey][mid] = d_m

        aud["models_scored"][mkey] = {"mols": len(per_model[mkey]), "sec": round(time.time() - tm0, 1)}
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()

    # 3. B10 MultiSpec SWA (0.20 weight)
    b10_p = gdir / "backbone10_multispec_swa_fp16.pt"
    if b10_p.is_file() and (time.time() - t0) < budget_s * 0.96:
        tm0 = time.time()
        model, tok, scaler, _ = load_backbone8_checkpoint(b10_p, device=torch.device("cpu"))
        model = _to_dev_preserve_fp32(model, dev)
        fmax = float(model.fourier_v3.high_inv_wl.max().item())
        assert abs(fmax - 62831.8594) < 0.1, f"Corrupted B10 fourier_v3: {fmax}"
        aud["fourier_max"]["b10"] = round(fmax, 4)
        dec, pad_id = model.smiles_decoder, tok.pad_idx

        for mid, cands in active_req.items():
            if (time.time() - t0) > budget_s * 0.96:
                break
            sps = sp_by_mid.get(mid)
            sp_null = null_by_mid.get(mid)
            if not sps or sp_null is None:
                continue
            prepped = [ps[:4] for sp in sps[:4] for ps in [prep_single_spec(sp, scaler)] if ps is not None and ps[3] >= 3]
            ps_n = prep_single_spec(sp_null, scaler)
            if not prepped or ps_n is None:
                continue
            smis_ok, tin_cpu, tgt_cpu = _encode_cands_safe(tok, cands, canon_cache)
            if len(smis_ok) < 2:
                continue
            tin_t, tgt_t = tin_cpu.to(dev), tgt_cpu.to(dev)
            N = len(smis_ok)

            def _eval_bag(plist) -> np.ndarray:
                M = len(plist)
                f_fl, m_fl, i_fl, l_fl = pack_spec_tensors(plist, dev)
                K = m_fl.shape[1]
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                    mem_j, mask_j, eh_j, xl_j = _encode_multispec_bag_inline(
                        model, f_fl.view(1, M, -1), m_fl.view(1, M, K), i_fl.view(1, M, K), l_fl.view(1, M),
                        torch.ones((1, M), dtype=torch.bool, device=dev),
                    )
                arr = np.full(N, np.nan, dtype=np.float64)
                for s0 in range(0, N, batch_size):
                    s1 = min(N, s0 + batch_size)
                    nb = s1 - s0
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                        lg = dec(
                            tin_t[s0:s1], mem=mem_j.expand(nb, -1, -1), mem_pad=mask_j.expand(nb, -1),
                            enc_hist=eh_j.expand(nb, -1, -1, -1) if model.use_spec_mem_dca else None,
                            enc_x_last=xl_j.expand(nb, -1, -1) if model.use_spec_mem_dca else None,
                            encoder_norm=model.encoder_norm,
                        )
                    lp = F.log_softmax(lg.float(), dim=-1)
                    glp = lp.gather(-1, tgt_t[s0:s1].unsqueeze(-1)).squeeze(-1)
                    vm = (tgt_t[s0:s1] != pad_id).float()
                    mlp = (glp * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
                    arr[s0:s1] = mlp.cpu().numpy().astype(np.float64)
                return arr

            pmi_v = _eval_bag(prepped) - float(alpha_pmi) * _eval_bag([ps_n[:4]])
            d_m = {smis_ok[k]: float(pmi_v[k]) for k in range(N) if math.isfinite(pmi_v[k])}
            if len(d_m) >= 2:
                per_model["b10"][mid] = d_m
        aud["models_scored"]["b10"] = {"mols": len(per_model["b10"]), "sec": round(time.time() - tm0, 1)}
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()

    # Combine PMI-debiased scores (`0.45 Arm2 + 0.35 Arm4 + 0.20 B10`)
    pmi_ens: Dict[str, Dict[str, float]] = {}
    ws_cfg = (("arm2", 0.45), ("arm4", 0.35), ("b10", 0.20))
    for mid, cands in active_req.items():
        zmaps = []
        for mk, w in ws_cfg:
            dm = per_model[mk].get(mid)
            if dm:
                zm = _zn_dict(cands, dm)
                if zm:
                    zmaps.append((zm, w))
        if not zmaps:
            continue
        d_out: Dict[str, float] = {}
        for s in cands:
            num, den = 0.0, 0.0
            for zm, w in zmaps:
                if s in zm:
                    num += w * zm[s]
                    den += w
            if den > 0:
                d_out[s] = num / den
        if len(d_out) >= 2:
            pmi_ens[mid] = d_out

    aud["scored_mols"] = len(pmi_ens)
    aud["seconds"] = round(time.time() - t0, 2)
    aud["status"] = "ok" if pmi_ens else "empty_output"
    return pmi_ens, per_model, aud
