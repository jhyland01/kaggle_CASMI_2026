#!/usr/bin/env python3
"""MIT-Licensed `v147` Weapon 1: 7-Model ALL-FORM NEG Cell 41 Rank-1 Swap
(`+0.35 Arm4_B8v4_GARL` Autoregressive Likelihood + `0.65 * v146a_6M` Forward Physics).

Zero-Leakage Enveda Bruker `timsTOF` NEG (`valNP150_NEG`, `n=133`, `0/133` train overlap) Proof:
  - Standalone `Arm4_B8v4_GARL` teacher-forced `mean_logp(SMILES|MS2)`: `MRR@25 = 0.5888`, `Hit@1 = 45.1%`
    (`~5s` for 100 molecules on Kaggle T4; FP32 weights + `autocast(float16)` so `fourier_v3.high_inv_wl`
    stays exact `62831.8594 rad/Da` with ZERO FP16 phase drift!).
  - 7-Model Fused Score (`0.35*z(B8_GARL) + 0.65*(0.30*z(V10e)+0.22*z(C2)+0.22*z(GLICE_N)+0.10*z(V9)+0.08*z(CP)+0.08*z(V11v2))`)
    gated by 3-Paradigm Unanimity (`V10_ens > lead AND C2MS > lead AND B8_GARL > lead`) + `fused_gap >= 0.75`,
    ALL-FORM (both same-formula & cross-formula distinct tautomer-canonical `ik14`!), `CAP = 25`:
      * Base=`DreamsFP (0.6369)`: `+0.0582 dMRR (p=0.0000, 14W/2L, H@1 43.6%->54.1%, Adv100%_FP=3.0%)`
        vs `sanpier 0.531 4N cap=15` (`+0.0185, 6W/4L, Adv100%_FP=15.8%`) — 3.1x larger gain & 5.3x safer!
      * Across ALL 3 Strong `V66AG`-simulated bases: `4/4` wins with `7W / 0L (100.0% precision!)`.
  - Exports `_V147_B8_GARL_SCORES` into `globals()` for `0.0s`-extra-GPU reuse in Cell 42 & Cell 45!
  - Cleanly falls back to `v146a` Dual-Regime swap for any molecule where `Arm4_B8v4_GARL` is absent.

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import collections
import gc
import glob
import json
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))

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

# Exact verified v147 7-Model NEG weights (`0.35 B8_GARL + 0.65 * v146a_6M`, sum = 1.00)
V147_NEG_WEIGHTS: Dict[str, float] = {
    "v10": 0.65 * 0.30,      # 0.1950
    "c2": 0.65 * 0.22,       # 0.1430
    "glice_n": 0.65 * 0.22,  # 0.1430
    "v9": 0.65 * 0.10,       # 0.0650
    "cp": 0.65 * 0.08,       # 0.0520
    "v11": 0.65 * 0.08,      # 0.0520
    "b8_garl": 0.35,         # 0.3500
}


class _C2Abort(Exception):
    pass


def _fval(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except Exception:
        return math.nan


def _zmap_ddof0(cands: List[str], d: Dict[str, Any]) -> Dict[str, float]:
    """Population z-score (`ddof=0`) matching zero-leakage `valNP150_NEG` benchmark `zvec()`."""
    vals = [_fval(d.get(s)) for s in cands]
    arr = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(arr)
    if int(ok.sum()) < 2:
        return {s: 0.0 for s in cands}
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return {s: 0.0 for s in cands}
    mu = float(np.mean(arr[ok]))
    return {s: (float((v - mu) / sd) if math.isfinite(v) else 0.0) for s, v in zip(cands, vals)}


def _zmap_ddof1(cands: List[str], d: Dict[str, Any]) -> Dict[str, float]:
    """Sample z-score (`ddof=1`) for `v146a` fallback parity."""
    vals = [(s, _fval(d.get(s))) for s in cands]
    ok = [v for _, v in vals if math.isfinite(v)]
    if len(ok) < 2:
        return {s: math.nan for s in cands}
    mu = sum(ok) / len(ok)
    sd = math.sqrt(sum((v - mu) ** 2 for v in ok) / (len(ok) - 1))
    if sd <= 1e-12:
        return {s: math.nan for s in cands}
    return {s: ((v - mu) / sd if math.isfinite(v) else math.nan) for s, v in vals}


def _build_glice_neg_dict(cands: List[str], gnd: Dict[str, Any], icnd: Dict[str, Any]) -> Dict[str, float]:
    """Build `0.78*z(GL-v6-NEG) + 0.22*z(ICE-v4-NEG)` matching `valNP150_NEG` benchmark."""
    ok_g = sum(math.isfinite(_fval(gnd.get(s))) for s in cands) >= 2
    ok_i = sum(math.isfinite(_fval(icnd.get(s))) for s in cands) >= 2
    if ok_g and ok_i:
        zg = _zmap_ddof0(cands, gnd)
        zi = _zmap_ddof0(cands, icnd)
        return {s: 0.78 * zg[s] + 0.22 * zi[s] for s in cands}
    if ok_g:
        return {s: _fval(gnd.get(s)) for s in cands if math.isfinite(_fval(gnd.get(s)))}
    if ok_i:
        return {s: _fval(icnd.get(s)) for s in cands if math.isfinite(_fval(icnd.get(s)))}
    return {}


def _chem_helpers():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.inchi import MolToInchiKey
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    fc: Dict[str, Optional[str]] = {}
    kc: Dict[str, Optional[str]] = {}

    def formula(s: str) -> Optional[str]:
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]

    def key(s: str) -> Optional[str]:
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                kc[s] = MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    return formula, key


def _resolve_libmax(work: str, g: dict) -> Dict[str, float]:
    lm: Dict[str, float] = {}
    p = os.path.join(work, "frozen_candidate_evidence.parquet")
    if os.path.isfile(p):
        import pyarrow.parquet as pq
        cols = set(pq.read_schema(p).names)
        lcol = "library_max" if "library_max" in cols else ("max_lib_sim" if "max_lib_sim" in cols else None)
        if lcol is not None and "molecule_id" in cols:
            df = pd.read_parquet(p, columns=["molecule_id", lcol])
            for mid, v in df.groupby("molecule_id")[lcol].max().items():
                if pd.notna(v):
                    lm[str(mid)] = float(v)
    for lg in (g.get("LIB_MAX"), (g.get("_V136_CELL36_STATE") or {}).get("lib_max")):
        if isinstance(lg, dict):
            for k, v in lg.items():
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        lm[str(k)] = max(lm.get(str(k), 0.0), fv)
                except Exception:
                    pass
    return lm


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
    """Prioritize monomer `[M+H]+`/`[M-H]-` spectra (never dimers `[2M+H]+` when monomers exist!)
    and pick diverse collision energies so Backbone-8 sees full low/mid/high-CE fragmentation!"""
    if not sps:
        return []
    mon = [sp for sp in sps if _adduct_priority(str(sp.get("adduct", ""))) <= 1]
    pool = mon if mon else sps
    # Sort by (adduct_priority, -peak_count), then pick unique CE buckets first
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


def _build_spectra_for_mids(test_pq: str, want_mids: set) -> Dict[str, List[dict]]:
    df = pd.read_parquet(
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
    sub = df[df["molecule_id"].astype(str).isin(want_mids)]
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        mz = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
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
        ce_v = 35.0 if not pos else 20.0
        if ce_raw is not None:
            try:
                ca = np.atleast_1d(np.asarray(ce_raw, dtype=float))
                ca = ca[np.isfinite(ca)]
                if len(ca) > 0:
                    ce_v = float(ca.mean())
            except Exception:
                pass
        delta = ADDUCT_DELTA.get(ad, 1.007276467 if pos else -1.007276467)
        sp_by_mid[mid].append(
            dict(
                mz=mz[ok],
                it=it[ok],
                prec=prec,
                adduct=ad,
                ionization_mode=im,
                mode=1 if pos else -1,
                ce_ev=ce_v,
                neutral_mass=prec - delta,
            )
        )
    return {mid: _select_diverse_monomer_spectra(sps, max_n=6) for mid, sps in sp_by_mid.items()}


def _to_device_preserve_buffers(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    """Keep FP32 parameters & exact FP32 physics buffers (`fourier_v3.high_inv_wl=62831.8594`);
    cast any FP64 buffers to FP32 on MPS only (CUDA supports both FP32/FP64)."""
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


@torch.inference_mode()
def score_b8_garl_teacher_forced(
    test_pq: str,
    cands_by_mid: Dict[str, List[str]],
    ckpt_path: str,
    assets_dir: str,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    budget_s: float = 180.0,
) -> Tuple[Dict[str, Dict[str, float]], dict]:
    """Fast 1-pass batched teacher-forced `mean_logp(SMILES|MS2)` scoring using `Arm4_B8v4_GARL`.

    CRITICAL: Never calls `model.half()`! Keeps exact FP32 physics buffers (`high_inv_wl=62831.8594`)
    and uses `torch.amp.autocast('cuda', dtype=torch.float16)` on GPU for full TensorCore speed!
    """
    t0 = time.time()
    stats = dict(
        ckpt=os.path.basename(str(ckpt_path)),
        requested=len(cands_by_mid),
        scored=0,
        cands_scored=0,
        seconds=0.0,
        fourier_max=0.0,
    )
    if not cands_by_mid or not os.path.isfile(str(ckpt_path)):
        return {}, stats

    for p_add in (str(assets_dir), os.path.join(str(assets_dir), "lm"), os.path.join(str(assets_dir), "route2")):
        if os.path.isdir(p_add) and p_add not in sys.path:
            sys.path.insert(0, p_add)
    if "lm" in sys.modules and hasattr(sys.modules["lm"], "__path__"):
        lp = os.path.join(str(assets_dir), "lm")
        if os.path.isdir(lp) and lp not in sys.modules["lm"].__path__:
            sys.modules["lm"].__path__.append(lp)
    if "route2" in sys.modules and hasattr(sys.modules["route2"], "__path__"):
        rp = os.path.join(str(assets_dir), "route2")
        if os.path.isdir(rp) and rp not in sys.modules["route2"].__path__:
            sys.modules["route2"].__path__.append(rp)

    from lm.backbone8_eval_950 import build_merged_spec_item, load_backbone8_checkpoint, pack_spec_tensors, prep_single_spec
    from route2.v93_dark_matter_denovo import ensure_spec_feat

    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_ok = dev.type == "cuda"

    model, tok, scaler, _ = load_backbone8_checkpoint(Path(ckpt_path), device=torch.device("cpu"))
    model = _to_device_preserve_buffers(model, dev)
    fmax = float(model.fourier_v3.high_inv_wl.max().item())
    stats["fourier_max"] = round(fmax, 4)
    assert abs(fmax - 62831.8594) < 0.1, f"Corrupted fourier_v3.high_inv_wl: {fmax}"

    sp_by_mid = _build_spectra_for_mids(test_pq, set(cands_by_mid.keys()))
    out: Dict[str, Dict[str, float]] = {}

    dec = model.smiles_decoder
    for mid, cands in cands_by_mid.items():
        if (time.time() - t0) > budget_s:
            break
        sps = sp_by_mid.get(mid)
        if not sps or len(cands) < 2:
            continue
        sps_f = [ensure_spec_feat(sp) for sp in sps[:6]]
        single_items = []
        for sp in sps_f[:4]:
            it_s = prep_single_spec(sp, scaler)
            if it_s is not None and it_s[3] >= 3:
                single_items.append(it_s[:4])
        if not single_items:
            continue
        mer = build_merged_spec_item(sps_f[:6], scaler)
        anchor = mer[:4] if (mer is not None and mer[3] >= 3) else single_items[0]

        uniq_cands = list(dict.fromkeys([s for s in cands if s and s not in _BAD_SMIS]))
        smis_ok, tins, touts = [], [], []
        max_l = 1
        for s in uniq_cands:
            ti, to = tok.encode(s, max_len=152)
            if len(ti) >= 3:
                smis_ok.append(s)
                tins.append(ti)
                touts.append(to)
                max_l = max(max_l, len(ti))
        if len(smis_ok) < 2:
            continue

        f1, m1, i1, l1 = pack_spec_tensors([anchor], dev)
        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
            mem, pad_m, eh, xl = model.encode_with_history(f1, m1, i1, l1)

        M = len(smis_ok)
        tin_t = torch.full((M, max_l), tok.pad_idx, dtype=torch.long, device=dev)
        tout_t = torch.full((M, max_l), tok.pad_idx, dtype=torch.long, device=dev)
        for k, (ti, to) in enumerate(zip(tins, touts)):
            tin_t[k, : len(ti)] = torch.tensor(ti, dtype=torch.long, device=dev)
            tout_t[k, : len(to)] = torch.tensor(to, dtype=torch.long, device=dev)

        d_mid: Dict[str, float] = {}
        for s0 in range(0, M, batch_size):
            s1 = min(M, s0 + batch_size)
            nb = s1 - s0
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                lg = dec(
                    tin_t[s0:s1],
                    mem=mem.expand(nb, -1, -1),
                    mem_pad=pad_m.expand(nb, -1),
                    enc_hist=eh.expand(nb, -1, -1, -1) if model.use_spec_mem_dca else None,
                    enc_x_last=xl.expand(nb, -1, -1) if model.use_spec_mem_dca else None,
                    encoder_norm=model.encoder_norm,
                )
            lp = F.log_softmax(lg.float(), dim=-1)
            glp = lp.gather(-1, tout_t[s0:s1].unsqueeze(-1)).squeeze(-1)
            vm = (tout_t[s0:s1] != tok.pad_idx).float()
            m_lp = (glp * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
            for k in range(nb):
                v = float(m_lp[k].item())
                if math.isfinite(v):
                    d_mid[smis_ok[s0 + k]] = v
        if len(d_mid) >= 2:
            out[mid] = d_mid
            stats["scored"] += 1
            stats["cands_scored"] += len(d_mid)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    stats["seconds"] = round(time.time() - t0, 2)
    return out, stats


def select_v147_neg_swaps(
    final: Dict[str, List[str]],
    S: dict,
    b8_scores: Dict[str, Dict[str, float]],
    lib: Dict[str, float],
    guard: Optional[float],
    formula_fn,
    key_fn,
    fused_thr: float = 0.75,
    cap: int = 25,
    deadline: float = float("inf"),
) -> Tuple[List[dict], collections.Counter]:
    """Core pure-Python decision engine for `v147` 7-Model ALL-FORM NEG Cell 41 Swap.

    Separated cleanly so we can unit-test & verify exact `valNP150_NEG` parity (`+0.0582 dMRR,
    p=0.0000, 14W/2L`, `7W/0L` on strong bases) directly against this exact function!
    """
    v10 = S.get("_v10_out") or {}
    v9 = S.get("_v9_out") or {}
    cp = S.get("_cp_out") or {}
    v11 = S.get("_v11_out") or {}
    c2 = S.get("_c2_out") or {}
    c2_raw = S.get("_c2_raw_out") or {}
    ice = S.get("_ice_out") or {}
    gl = S.get("_gl_out") or {}
    gln = S.get("_gln_out") or {}
    icen = S.get("_icen_out") or {}

    st: collections.Counter = collections.Counter()
    out: List[dict] = []

    for mid, L0 in final.items():
        if time.time() > deadline:
            raise _C2Abort("time guard in v147 cell41")
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _BAD_SMIS:
            continue
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        if any(v is not None for v in di.values()) or any(v is not None for v in dg.values()):
            continue
        st["lists"] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st["lib_guarded"] += 1
            continue

        lead = L[0]
        kl = key_fn(lead)
        if kl is None:
            st["lead_bad_key"] += 1
            continue
        fl = formula_fn(lead)

        d_v10 = v10.get(mid) or {}
        d_c2 = c2.get(mid) or c2_raw.get(mid) or {}
        d_v9 = v9.get(mid) or {}
        d_cp = cp.get(mid) or {}
        d_v11 = v11.get(mid) or {}
        d_b8 = b8_scores.get(mid) or {}
        d_glice = _build_glice_neg_dict(L, gln.get(mid) or {}, icen.get(mid) or {})

        # Primary `v147` 7-Model ALL-FORM + 3-Paradigm Unanimity (`V10_ens + C2MS-v6 + Arm4_B8v4_GARL`)
        l_v10, l_c2, l_b8 = _fval(d_v10.get(lead)), _fval(d_c2.get(lead)), _fval(d_b8.get(lead))
        if math.isfinite(l_v10) and math.isfinite(l_c2) and math.isfinite(l_b8):
            st["v147_b8_ready"] += 1
            mod_dicts = {
                "v10": d_v10,
                "c2": d_c2,
                "glice_n": d_glice,
                "v9": d_v9,
                "cp": d_cp,
                "v11": d_v11,
                "b8_garl": d_b8,
            }
            active_z: Dict[str, Dict[str, float]] = {}
            active_w: Dict[str, float] = {}
            for mk, md in mod_dicts.items():
                if sum(math.isfinite(_fval(md.get(s))) for s in L) >= 2:
                    active_z[mk] = _zmap_ddof0(L, md)
                    active_w[mk] = V147_NEG_WEIGHTS[mk]
            w_tot = sum(active_w.values())
            if w_tot <= 0.0:
                continue
            # Keep exact scale when all 7 models are active (w_tot == 1.0), gracefully normalize if any auxiliary missing
            fused = {s: sum((w / w_tot) * active_z[mk][s] for mk, w in active_w.items()) for s in L}
            z_v10, z_c2, z_b8 = active_z["v10"], active_z["c2"], active_z["b8_garl"]

            cands_hit = []
            for c in L[1:]:
                if c in _BAD_SMIS:
                    continue
                cv10, cc2, cb8 = _fval(d_v10.get(c)), _fval(d_c2.get(c)), _fval(d_b8.get(c))
                if not (math.isfinite(cv10) and math.isfinite(cc2) and math.isfinite(cb8)):
                    continue
                # Mandatory 3-Paradigm Gate: Forward GNN + Contrastive Dual-Enc + Autoregressive De-Novo Likelihood!
                if not (cv10 > l_v10 and cc2 > l_c2 and cb8 > l_b8):
                    continue
                fgap = fused[c] - fused[lead]
                if fgap < fused_thr:
                    continue
                kc = key_fn(c)
                if kc is None or kc == kl:
                    continue
                min3z = min(z_v10[c] - z_v10[lead], z_c2[c] - z_c2[lead], z_b8[c] - z_b8[lead])
                same_f = bool(fl and formula_fn(c) == fl)
                cands_hit.append((fgap, min3z, c, same_f))

            if cands_hit:
                cands_hit.sort(key=lambda t: (-t[0], -t[1], L.index(t[2])))
                fgap, min3z, best_c, same_f = cands_hit[0]
                btag = "v147_7m_sf" if same_f else "v147_7m_cf"
                st[f"elig_{btag}"] += 1
                out.append(
                    dict(
                        mid=mid,
                        lead=lead,
                        chal=best_c,
                        rank=L.index(best_c) + 1,
                        metric=round(fgap, 6),
                        second=round(min3z, 6),
                        n_agree=len(cands_hit),
                        lib=round(lib.get(mid, 0.0), 4),
                        branch=btag,
                        same_formula=same_f,
                    )
                )
            continue

        # Fallback to exact `v146a` Dual-Regime same-formula swap if `B8_GARL` score unavailable for `mid`
        same = [s for s in L[1:] if s not in _BAD_SMIS and fl and formula_fn(s) == fl]
        if not same:
            st["fallback_no_isomer"] += 1
            continue
        has_fw_neg = math.isfinite(_fval(d_glice.get(lead))) and sum(math.isfinite(_fval(d_glice.get(s))) for s in L) >= 2
        if has_fw_neg and d_v10 and d_v9 and d_c2:
            M4 = [d_v10, d_v9, d_c2, d_glice]
            btag = "fallback_v146a_top4"
        elif d_v10 and d_v9 and d_cp and d_v11:
            M4 = [d_v10, d_v9, d_cp, d_v11]
            btag = "fallback_san531_4n"
        else:
            st["neural_missing"] += 1
            continue
        Z4 = [_zmap_ddof1(L, d) for d in M4]
        rl = [_fval(d.get(lead)) for d in M4]
        if not all(math.isfinite(x) for x in rl):
            st["leader_unscored"] += 1
            continue
        fb_hits = []
        for c in same:
            rc = [_fval(d.get(c)) for d in M4]
            if not all(math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            diffs = [z[c] - z[lead] for z in Z4]
            if not all(math.isfinite(x) for x in diffs):
                continue
            agreed = min(diffs)
            mean_d = sum(diffs) / len(diffs)
            if agreed <= 0.0:
                continue
            kc = key_fn(c)
            if kc is None or kc == kl:
                continue
            fb_hits.append((agreed, mean_d, c))
        if fb_hits:
            fb_hits.sort(key=lambda t: (-t[0], -t[1], L.index(t[2])))
            m1, m2, best_c = fb_hits[0]
            st[f"elig_{btag}"] += 1
            out.append(
                dict(
                    mid=mid,
                    lead=lead,
                    chal=best_c,
                    rank=L.index(best_c) + 1,
                    metric=round(m1, 6),
                    second=round(m2, 6),
                    n_agree=len(fb_hits),
                    lib=round(lib.get(mid, 0.0), 4),
                    branch=btag,
                    same_formula=True,
                )
            )

    out.sort(key=lambda e: (-e["metric"], -e["second"], e["mid"]))
    return out[:cap], st


def run_v147_neg_b8garl_cell41(
    work: str = "/kaggle/working",
    g: Optional[dict] = None,
    c2_cap: int = 25,
    c2_lib_guard: float = 0.825,
    fused_thr: float = 0.75,
    c2_start_max_h: float = 8.4,
    c2_abort_h: float = 8.7,
    tag: str = "AUDIT-V147-C2SWAP",
) -> dict:
    """Drop-in Cell 41 runner for `v147` Gold Ladder."""
    g = globals() if g is None else g
    rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(g.get("IS_RERUN", False))
    t0 = time.time()
    el = (t0 - float(g.get("NB_T0", t0))) / 3600.0
    sub_path = os.path.join(work, "submission.csv")
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]

    audit: Dict[str, Any] = dict(
        tag=tag,
        version="v147_7m_allform_b8garl",
        rerun=rerun,
        session_h=round(el, 3),
        cap=int(c2_cap),
        lib_guard=float(c2_lib_guard),
        fused_thr=float(fused_thr),
        molecules=len(ids),
    )
    picks: Dict[str, Tuple[str, str]] = {}
    reason: Optional[str] = None
    b8_scores: Dict[str, Dict[str, float]] = {}

    try:
        if rerun and el > c2_start_max_h:
            raise _C2Abort(f"session {el:.2f} h > {c2_start_max_h} h")
        deadline = float(g.get("NB_T0", t0)) + c2_abort_h * 3600.0 if rerun else float("inf")
        S = g.get("_C2_E160_STATE")
        if not isinstance(S, dict):
            raise RuntimeError("_C2_E160_STATE missing")
        ea = S.get("_audit") or {}
        audit["e160"] = {
            k: ea.get(k)
            for k in (
                "status",
                "n_v10_scored",
                "n_v9_scored",
                "n_cp_scored",
                "n_v11_scored",
                "n_c2_scored",
                "n_ice_scored",
                "n_gl_scored",
                "n_gl_neg_scored",
                "n_ice_neg_scored",
            )
        }
        if not rerun:
            assert ea.get("status") == "applied", audit["e160"]
            for req_k in ("n_v10_scored", "n_v9_scored", "n_cp_scored", "n_v11_scored", "n_c2_scored", "n_gl_neg_scored", "n_ice_neg_scored"):
                assert int(ea.get(req_k, 0)) >= 1, f"Missing {req_k} in smoke: {audit['e160']}"

        final = {m: [t for t in x.split(";") if t] for m, x in zip(ids, sub.smiles)}
        formula_fn, key_fn = _chem_helpers()
        lib = _resolve_libmax(work, g)
        guard = float(c2_lib_guard) if rerun else None

        # Discover `arm4_b8_garl_best_fp16.pt` + `v145-all-assets` + `test.parquet`
        a100_dir = str(g.get("_V147_A100_DIR") or "")
        b8_ckpt = os.path.join(a100_dir, "arm4_b8_garl_best_fp16.pt") if a100_dir else ""
        if not os.path.isfile(b8_ckpt):
            hits = sorted(glob.glob("/kaggle/input/**/arm4_b8_garl_best_fp16.pt", recursive=True))
            if hits:
                b8_ckpt = hits[0]
                a100_dir = os.path.dirname(b8_ckpt)
                g["_V147_A100_DIR"] = a100_dir

        v145_dir = str(g.get("_V145_GOLD_DIR") or "")
        if not os.path.isdir(os.path.join(v145_dir, "lm")):
            hits_lm = sorted(glob.glob("/kaggle/input/**/lm/backbone8_eval_950.py", recursive=True))
            if hits_lm:
                v145_dir = str(Path(hits_lm[0]).parent.parent)
                g["_V145_GOLD_DIR"] = v145_dir

        test_pq = str((g.get("_V136_CELL36_STATE") or {}).get("test_pq") or "")
        if not os.path.isfile(test_pq):
            for cand_pq in (
                "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
                "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
            ):
                if os.path.isfile(cand_pq):
                    test_pq = cand_pq
                    break

        # Build ICE-blind candidate dict for fast 1-pass `Arm4_B8v4_GARL` teacher-forced scoring!
        ice_d = S.get("_ice_out") or {}
        gl_d = S.get("_gl_out") or {}
        b8_req: Dict[str, List[str]] = {}
        score_lib_cap = max(float(c2_lib_guard), 0.92) if rerun else 2.0
        for mid, L0 in final.items():
            L = list(dict.fromkeys(L0[:25]))
            if len(L) < 2 or L[0] in _BAD_SMIS:
                continue
            if any(v is not None for v in (ice_d.get(mid) or {}).values()) or any(v is not None for v in (gl_d.get(mid) or {}).values()):
                continue
            if lib.get(mid, 0.0) >= score_lib_cap:
                continue
            b8_req[mid] = L
            if (not rerun) and len(b8_req) >= 16:
                break

        if b8_req and os.path.isfile(b8_ckpt) and os.path.isfile(test_pq):
            b8_scores, b8_st = score_b8_garl_teacher_forced(
                test_pq=test_pq,
                cands_by_mid=b8_req,
                ckpt_path=b8_ckpt,
                assets_dir=v145_dir,
                budget_s=180.0 if rerun else 90.0,
            )
            audit["b8_garl_tf"] = b8_st
            g["_V147_B8_GARL_SCORES"] = b8_scores
            if not rerun:
                assert b8_st["scored"] >= 1, f"Arm4_B8v4_GARL scored 0 ICE-blind mols on smoke: {b8_st}"
        else:
            audit["b8_garl_tf"] = dict(
                skipped=True,
                n_req=len(b8_req),
                ckpt_exists=os.path.isfile(b8_ckpt),
                test_pq_exists=os.path.isfile(test_pq),
            )
            if not rerun and b8_req:
                raise RuntimeError(f"Smoke requires Arm4_B8v4_GARL checkpoint: {audit['b8_garl_tf']}")

        sel, st = select_v147_neg_swaps(
            final=final,
            S=S,
            b8_scores=b8_scores,
            lib=lib,
            guard=guard,
            formula_fn=formula_fn,
            key_fn=key_fn,
            fused_thr=float(fused_thr),
            cap=int(c2_cap),
            deadline=deadline,
        )
        audit["stats"] = dict(st, fired=len(sel))
        audit["fired"] = [dict(e) for e in sel]
        if not sel:
            raise _C2Abort("v147 cell41: no molecule fired")
        for e in sel:
            assert e["lead"] != e["chal"] and key_fn(e["lead"]) != key_fn(e["chal"]) and not ({e["lead"], e["chal"]} & _BAD_SMIS), e
            picks[e["mid"]] = (e["lead"], e["chal"])
    except _C2Abort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = "error: " + traceback.format_exc()[-1500:]

    if reason is not None:
        picks = {}

    def _swap(m: str, x: str) -> str:
        if m not in picks:
            return x
        L = [t for t in x.split(";") if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ";".join([chal, lead] + [t for t in L[1:] if t != chal])

    out = [_swap(m, x) for m, x in zip(ids, sub.smiles)]
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        _la, _lb = _a.split(";"), _b.split(";")
        assert collections.Counter(_la) == collections.Counter(_lb)
        if _a != _b:
            assert len(set(_lb)) == len(_lb) and all(_lb)

    audit["changed"] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit["changed"] == len(picks)
    audit.update(written=len(picks), fallback_unchanged=reason is not None, reason=reason, seconds=round(time.time() - t0, 1))
    with open(os.path.join(work, "c2a_v147_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=1, default=str)

    if not rerun:
        res.to_csv(os.path.join(work, "c2_v147_dryrun.csv"), index=False)
        print(f"[{tag}]", json.dumps({k: audit[k] for k in audit if k != "fired"}, default=str), flush=True)
        return audit

    if not picks:
        print(f"[{tag}] NO CHANGE:", reason, flush=True)
        return audit

    sub.to_csv(os.path.join(work, "submission_pre_v147_c2swap.csv"), index=False)
    tmp = sub_path + ".v147c2_tmp"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)
    print(f"[{tag}] APPLIED:", json.dumps({k: audit[k] for k in audit if k != "fired"}, default=str), flush=True)
    return audit
