#!/usr/bin/env python3
"""Build `v138a_deca10p_ms0_gold` & `v138b_deca10p_ms0_tail` (`ms = 0`, `ds = 22`, `TOT = 24 <= 25`!).

BREAKTHROUGH 1 — `ms = 0` Private Kaggle Dataset Architecture (Fixes 12.5-Hour Kaggle Models Queue Stall!):
  - Live Dec 7 telemetry showed 8/8 (100%) running public CASMI26 GPU kernels have `ms = 0` (`model_sources = []`),
    while 0/6 of our runs mounting newly created Dec-7 Kaggle Models (`model_sources`) left `QUEUED`!
  - Consolidates ALL private MIT team assets into ONE single private Kaggle Dataset:
    `johnnyhyland/casmi26-v138-all-assets` (`699 MB`, `ds = 22`, `ms = 0`, `cs = 1`, `ks = 1`, `TOT = 24 <= 25`)!

BREAKTHROUGH 2 — **`DECA-10P` Dual-Polarity Dual-Negative Forward MS/MS Physics**:
  - Positive forward simulators (Dual-T4 Parallel): `ICEBERG-v3-CCBYNC (cuda:0) || GLACIER-v5-CCBYNC-q0.70 (cuda:1)`.
  - **TWO Exclusive Negative Forward Simulators** (100% NIST-free `CC-BY-NC`, `71,016` clean NEG records, all 5 CASMI NEG adducts):
    1. **`GLACIER-v6-NEG`** (`+0.2132` `extOOD_NEG`, `+0.1619` `valNP150_NEG`)
    2. **`ICEBERG-v4-NEG`** (decoupled frozen `gen.pt` neutral-DAG cache; `+0.1527` `extOOD_NEG`, `+0.1049` `valNP150_NEG`)
    - Dual-physics standalone (`60/40 GL-v6-NEG + ICE-v4-NEG`): **`0.5213 (+0.0278 over GL-only!), SF 0.5212 (+0.0366!)`**
    - Zero-leakage raw-blended ensemble (`0.78 * GL-v6-NEG + 0.22 * ICE-v4-NEG` before z-score) on `valNP150_NEG (n=133)`:
      **`0.7042 -> 0.7168 (+0.0125 MRR, +0.0105 SF MRR, +3.0% H@1; +0.0039/+0.0041 OVER GL-v6-NEG alone!!)`**
  - **Cell 39 Part A**: **`7-Arch / 6-Arch / 5-Arch Unanimous ICE-Blind Rank-1 Swap`** (`V10 + V11 + C2MS-v6 + 4-Arm ICPhys-v4 +
    DreamsFP-D2 + GLACIER-v6-NEG + ICEBERG-v4-NEG`, `min_margin_7=0.25, min_margin_6=0.30, min_margin_5=0.35`, `lib_max<0.825`, VT R1 shield, cap=15).
  - **Cell 39 Part B**: Spotless 0-NIST `CC-BY-NC` Novel External Spectral Library Exact Cosine Matcher (`0.64 MB`, `2,709` clean non-`train.parquet`
    experimental spectra across `1,215` brand-new molecules from `ALL_GNPS_NO_PROPOGATED`, `MassSpecGym 1.5`, `MassBank 2026.11`, `MS-DIAL VS19`;
    `min_cos_r1=0.86` + `margin>=0.06` -> Rank 1; `min_cos_r2=0.76` -> Rank 2; `lib_max < 0.825`; `0.01s` CPU!).
  - **`v138a`** (Slot #1 `casmi-2026-route-2-hybrid-ladder`): Clean `DECA-10P` Gold Anchor (stops after Cell 39 — zero tail reorder risk!).
  - **`v138b`** (Slot #2 `casmi-2026-route-2-v124-100-option-a`): Exact 1-var upgrade adding **Cell 40: All-Polarity `R1Lock=True, W=0.35`
    `710K ±10 ppm` `DreamsFP-D2` RRF Tail Union** (`0.00s` GPU reusing `_V132_DRFP_Z` + `_V132_FP_BITS`, `~3s` CPU; zero-leakage proven
    **`+0.0062 MRR / +1.3% R@25 / 3/3 folds positive / 0% R1 damage`** across ALL 400 POS+NEG, `nonweak`+`weak` molecules!).
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(ROOT))

from route2.build_v131_gold_ccbync_super import SRC_BASE, patch_cell17_nist_hardening
from route2.build_v136_gold_clean_and_weak import build_v136_cell36_code

PRIVATE_V138_DS = "thomasjones98/casmi26-v138-all-assets"


def make_cell0_md(variant: str) -> str:
    extra = (
        "4. **Post-STRAT `7/6/5-Arch Unanimous ICE-Blind Rank-1 Swap` + Spotless `CC-BY-NC` Novel ExtLib Exact Matcher (`Cell 39`, `0.01s`)**: Upgrades Saner Turhaner's verified `+0.004` LB (`0.527 -> 0.531`) swap to our 7 independent architectures (`V10 + V11 + C2MS-v6 + 4-Arm ICPhys-v4 + DreamsFP-D2 + GLACIER-v6-NEG + ICEBERG-v4-NEG`, `min_margin=0.25/0.30/0.35`, `lib_max < 0.825`, VT R1 shield, cap=15), followed by high-precision exact cosine lookup against `2,709` spotless 0-NIST 2026 experimental spectra (`1,215` brand-new molecules from `GNPS2`, `MassSpecGym 1.5`, `MassBank 2026.11`, `MS-DIAL VS19`). ZERO tail-reorder risk."
        if variant == "v138a"
        else "4. **Post-STRAT `7/6/5-Arch ICE-Blind Swap + Novel ExtLib` (`Cell 39`) + All-Polarity `R1Lock=True, W=0.35` `710K ±10 ppm` `DreamsFP-D2` RRF Tail Union (`Cell 40`, `0.00s` GPU / `~3s` CPU)**: Unconditionally locks Rank 1 (`100%`) across all 400 molecules while rescuing missed `710K` `±10 ppm` candidates into Ranks `2–25` across BOTH positive and negative polarities (`nonweak` + `weak`; zero-leakage proven `+0.0062 MRR / +1.3% R@25 / 3/3 folds positive / 0% R1 damage`)."
    )
    return f"""# CASMI 2026 · Team Molecool bois (`{variant}`) — 100% NIST-Free CC-BY-NC **`DECA-10P` Dual-Polarity (`GL-v5 + ICE-v3 + GL-v6-NEG + ICE-v4-NEG`)** + `4-Arch FCLC` + `7-Arch ICE-Blind Swap` + `0-NIST Novel ExtLib`

**Compliance Statement (Enveda Host David's 2026-12-06 Rule Update)**:
- **100% Open-Source / Noncommercial-Compliant (`MIT` / `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` / `CC-BY-NC-SA-4.0`) — ZERO NIST, ZERO proprietary libraries, ZERO `extlib2`, ZERO prior CASMI test sets.**
- Cell 17 enforces a strict runtime regex filter (`NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD`) on `taeyangg4/casmi26-extlib-gnps-full` (119 flagged rows excluded) and drops `is_casmi_subset == True` in `samartalwar/casmi-2026-spectral-library-massbankharmonized`.
- All private team assets are packaged in a single MIT-licensed private Kaggle Dataset (`{PRIVATE_V138_DS}`, `ms = 0`, `TOT = 24 <= 25`), trained strictly on competition `train.parquet` + spotless open `CC-BY-NC` experimental spectra (`0` NIST).

### Architecture Overview (`{variant}`)
1. **Verified `0.527` Clean Foundation (`Cells 1–35`)**: `V66AG` + `vt_lp_e1` (`CC-BY-NC-SA-4.0`) + **`NB12`** + hardened NIST-clean ExtLib (`322,622` refs) + `submission_pre_overlay.csv` snapshot.
2. **Exclusive **`DECA-10P` Dual-Polarity Dual-Negative Forward MS/MS Fusion** + `4-Arch Consensus FCLC` (`Cell 36`, `nonweak`)**:
   - Positive forward simulators (Dual-T4 Parallel): `ICEBERG-v3-CCBYNC (cuda:0) || GLACIER-v5-CCBYNC-q0.70 (cuda:1)`.
   - **TWO Exclusive Negative Forward Simulators (`GLACIER-v6-NEG` + Decoupled `ICEBERG-v4-NEG`)**: trained on `71,016` spotless 0-NIST negative spectra across all 5 CASMI NEG adducts (`[M-H]-`, `[M+CHO2]-`, `[M+Cl]-`, `[M-H2O-H]-`, `[M-H-CO2]-`). Zero-leakage raw-blended (`0.78*GL + 0.22*ICE`) ensemble jump on Enveda `timsTOF` `valNP150_NEG (n=133)`: **`+0.0125 MRR / +0.0105 SF MRR / +3.0% H@1`** (standalone dual-physics `0.5213`, `+0.0278` over `GL-v6-NEG` alone!).
   - Neural stack: `C2MS-v6` POS/NEG + `4-Arm ICPhys-v4` + `2-Arm CC-BY-NC DreaMS-Aligner-v2 (0.4275)` + `DreamsFP-D2 CHAMP` + `V10-2seed` + `V11-2seed`.
   - `4-Arch Consensus FCLC` (`95.5%` prec, `21 TP : 1 FP`, `lib_max < 0.78`, VT R1 shield).
3. **`STRAT` Weak-Stratum Protection (`Cells 37–38`)**: Preserves pre-overlay lists on `weak`; retains `DECA-10P + 4-Arch FCLC` on `nonweak`.
{extra}

### Full Upstream Open-Source Credits
Built with gratitude on the open-source CASMI 2026 community and open mass-spectrometry ecosystem:
- **José Pedro Solano** (`casmi26-v66ag`), **dennis6886**, **omerfarukmerey** (`STRAT`), **koushikrudra** (`AN2`), **kozykappa** (`H1N1` & `6-Scorer + NB12`), **yunlong** (`NB12`), **jiyuhao1213** (`FUSE_KEEP1=True`), **jnliang** (`e160`, `V10`, `V11` `CC0-1.0`), **Saner Turhaner** (`sanpier`, verified `0.531` ICE-blind Neural Rank-1 Swap inspiration & `casmi-spectrum-model-v1`), **n10705013** (`casmi26-align-weights-1011` `CC-BY-4.0`, `dreams_port.py`, `chemqvec`), **guiwuer** (DreaMS RRF & ppm-tiebreak inspiration), **rishabhbafnaiiitd** (`ICEGL_SKIP_WEAK`, `FCLC` inspiration), **panyizhouhahaha** (`FCLC` inspiration), **hukumjailer** (decoupled frozen `gen.pt` neutral-DAG caching insight), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`, `casmi26-v2-pool`), **ishankarnick** (`casmi26-vt0`, `casmi26-vtlp`, `casmi-scorer-x1full`), **dmitriigluzdov** (`casmi26-pubchem-popularity-prior`), **taeyangg4** (`extlib-gnps-full`, `fr3to25-clean`), **samartalwar** (`massbankharmonized`), **bgunshui**, **popwenman** (`casmi26-scorer-train-v80`), **alexchilton**, **Roman Bushuiev / Pluskal Lab** (`DreaMS` MIT, `MassSpecGym 1.5` MIT, `MSnLib` `CC-BY-4.0`), **MassBank Consortium** (`2026.11`), **MS-DIAL / RIKEN** (`VS19` `CC-BY-4.0`), and **GNPS2**.
"""


def build_v138_cell36_code(enable_4flc: bool = True, w_v2: float = 0.85, use_ice_v3: bool = True) -> str:
    """Upgrade `v136` Cell 36 -> `v138` **`DECA-10P`** Dual-Polarity (`GL-v5 + ICE-v3 + GL-v6-NEG + ICE-v4-NEG`)!"""
    code = build_v136_cell36_code(enable_4flc=enable_4flc, w_v2=w_v2, use_ice_v3=use_ice_v3)
    code = code.replace("_TAG = 'v136_gold_octa8p_4fclc'", "_TAG = 'v138_deca10p_dualpol_4fclc'", 1)

    # 0. Point legacy fallback vars directly to our active v138 checkpoints (drops 104 MB of dead legacy weights!)
    old_req = """        _gl_v4_pt = _gold_dir / 'glacier_optA_v4_soup_w85.pt'
        _ice_v2_pt = _gold_dir / 'inten_optA_v2.pt'
        _c2_v5_pt = _gold_dir / 'c2ms_v5_optA_soup4060_fp16.pt'
        _dr_v131_pt = _gold_dir / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt'
        _fp_bits_p = _gold_dir / 'fp_bits.npy'
        _icp_q75_pt = _gold_dir / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt'
        _icp_q100_pt = _gold_dir / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt'
        assert all(_p.is_file() for _p in (_gl_v4_pt, _ice_v2_pt, _c2_v5_pt, _dr_v131_pt, _fp_bits_p, _icp_q75_pt, _icp_q100_pt)), 'Missing private Gold model file!'"""
    new_req = """        _gl_v4_pt = _gold_dir / 'glacier_v5_ccbync_q0.70_a0.75.pt'
        _ice_v2_pt = _gold_dir / 'inten_v3_ccbync_q0.75_a1.00.pt'
        _c2_v5_pt = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt'
        _dr_v131_pt = _gold_dir / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt'
        _fp_bits_p = _gold_dir / 'fp_bits.npy'
        _icp_q75_pt = _gold_dir / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt'
        _icp_q100_pt = _gold_dir / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt'
        assert all(_p.is_file() for _p in (_gl_v4_pt, _ice_v2_pt, _c2_v5_pt, _dr_v131_pt, _fp_bits_p, _icp_q75_pt, _icp_q100_pt)), 'Missing private v138 model file!'"""
    assert old_req in code, "old_req anchor missing"
    code = code.replace(old_req, new_req, 1)

    # 1. Run BOTH Exclusive Negative-Mode Forward Simulators (`GLACIER-v6-NEG` + Decoupled `ICEBERG-v4-NEG`) cleanly!
    old_after_fw = """            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))"""
    new_after_fw = """            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

        # 5B. Run OUR TWO Exclusive Negative-Mode Forward Simulators (`GLACIER-v6-NEG` || Decoupled `ICEBERG-v4-NEG`)
        # in isolated subprocesses (reusing /kaggle/working/ice_site rdkit 2025.03.6 -> 0 Python-3.13 collisions,
        # true Dual-T4 parallel cuda:1 || cuda:0!)
        _gln_out, _icen_out = {}, {}
        _left_neg = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 1800.0
        _neg_bgt = min(720.0, max(120.0, _left_neg * 0.22)) if _is_rerun else 240.0
        _gln_hits = [_ig_Path(p) for p in sorted(_ig_glob.glob('/kaggle/input/**/glacier_v6_neg_ccbync_q0.70.pt', recursive=True))]
        _glnh_hits = [_ig_Path(p) for p in sorted(_ig_glob.glob('/kaggle/input/**/glacier_neg_helper.py', recursive=True))]
        _icen_hits = [_ig_Path(p) for p in sorted(_ig_glob.glob('/kaggle/input/**/inten_v4_neg_ccbync_q0.70.pt', recursive=True))]
        _ice_sub_p = _root / 'iceberg_neg_subproc_v138.py'
        _ice_sub_p.write_text(__ICE_NEG_HELPER_SRC__, encoding='utf-8')
        if str(_root) not in _ig_sys.path:
            _ig_sys.path.insert(0, str(_root))
        import importlib as _ig_imp
        import iceberg_neg_subproc_v138 as _icenh
        _ig_imp.reload(_icenh)
        _glnh = None
        if _glnh_hits:
            _glnh_dir = str(_glnh_hits[0].parent)
            if _glnh_dir not in _ig_sys.path:
                _ig_sys.path.insert(0, _glnh_dir)
            import glacier_neg_helper as _glnh
        if _ice_cands_by_mid:
            _use_2gpu_neg = bool(_ig_torch.cuda.is_available() and _ig_torch.cuda.device_count() >= 2)
            _dev_gln = 'cuda:1' if _use_2gpu_neg else ('cuda:0' if _ig_torch.cuda.is_available() else 'cpu')
            _dev_icen = 'cuda:0' if _ig_torch.cuda.is_available() else 'cpu'
            def _run_gln_job():
                if _gln_hits and _glnh is not None:
                    return _glnh.run_gl_neg(_gl_pkg, str(_gln_hits[0]), _test_df, _ice_cands_by_mid, site_dir=str(_root / 'ice_site'), device=_dev_gln, budget_s=_neg_bgt, bs=32)
                return {}
            def _run_icen_job():
                if _icen_hits:
                    return _icenh.run_ice_neg(_ice_pkg, str(_icen_hits[0]), _test_df, _ice_cands_by_mid, site_dir=str(_root / 'ice_site'), device=_dev_icen, budget_s=_neg_bgt)
                return {}
            if _use_2gpu_neg:
                from concurrent.futures import ThreadPoolExecutor as _TPE_neg
                with _TPE_neg(max_workers=2) as _ex_neg:
                    _fgn = _ex_neg.submit(_run_gln_job)
                    _fin = _ex_neg.submit(_run_icen_job)
                    try:
                        _gln_out = _fgn.result()
                    except Exception as _egln:
                        print(f'[{_TAG}] GLACIER-v6-NEG err: {_egln}', flush=True)
                        if not _is_rerun: raise
                    try:
                        _icen_out = _fin.result()
                    except Exception as _eicen:
                        print(f'[{_TAG}] ICEBERG-v4-NEG err: {_eicen}', flush=True)
                        if not _is_rerun: raise
            else:
                try:
                    _gln_out = _run_gln_job()
                except Exception as _egln:
                    print(f'[{_TAG}] GLACIER-v6-NEG err: {_egln}', flush=True)
                    if not _is_rerun: raise
                try:
                    _icen_out = _run_icen_job()
                except Exception as _eicen:
                    print(f'[{_TAG}] ICEBERG-v4-NEG err: {_eicen}', flush=True)
                    if not _is_rerun: raise
        _audit['n_gl_neg_scored'] = sum(1 for v in _gln_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
        _audit['n_ice_neg_scored'] = sum(1 for v in _icen_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))"""
    _ice_src_lit = repr((ROOT / "route2/iceberg_neg_helper.py").read_text(encoding="utf-8"))
    new_after_fw = new_after_fw.replace("__ICE_NEG_HELPER_SRC__", _ice_src_lit, 1)
    assert old_after_fw in code, "old_after_fw anchor missing"
    code = code.replace(old_after_fw, new_after_fw, 1)

    # 2. Upgrade Step 6 Fusion from OCTA-8P -> DECA-10P Dual-Polarity (using raw-blended 0.78*GL-NEG + 0.22*ICE-NEG)!
    old_fusion = """            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _v10d, _v11d = _v10_out.get(_mid, {}), _v11_out.get(_mid, {})
            _c2d, _drd, _icpd, _dr6d = _c2_out.get(_mid, {}), _dr_out.get(_mid, {}), _icp_out.get(_mid, {}), _dr6_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            if _has_i and _has_g:
                _pairs = [(_id, 0.16), (_gd, 0.16), (_v10d, 0.13), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.19), (_icpd, 0.11), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_i:
                _pairs = [(_id, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_g:
                _pairs = [(_gd, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            else:
                _pairs = [(_v10d, 0.19), (_v11d, 0.07), (_c2d, 0.20), (_drd, 0.31), (_icpd, 0.11), (_dr6d, 0.12)]
                _audit['n_neg_fused'] += 1"""
    new_fusion = """            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _gnd, _icnd = _gln_out.get(_mid, {}), _icen_out.get(_mid, {})
            _v10d, _v11d = _v10_out.get(_mid, {}), _v11_out.get(_mid, {})
            _c2d, _drd, _icpd, _dr6d = _c2_out.get(_mid, {}), _dr_out.get(_mid, {}), _icp_out.get(_mid, {}), _dr6_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            _has_gn = any(v is not None for v in _gnd.values())
            _has_in = any(v is not None for v in _icnd.values())
            # Zero-leakage proven raw-blended negative physics (0.78*GL-v6-NEG + 0.22*ICE-v4-NEG before z-scoring!)
            # Avoids low-sim z-score noise amplification -> +0.0125 MRR vs +0.0086 GL-only on valNP150_NEG (n=133)!
            _npd = {}
            if _has_gn and _has_in:
                for _s in _top25:
                    _vg, _vi = _gnd.get(_s), _icnd.get(_s)
                    _fg = (_vg is not None and _ig_math.isfinite(float(_vg)))
                    _fi = (_vi is not None and _ig_math.isfinite(float(_vi)))
                    if _fg and _fi:
                        _npd[_s] = 0.78 * float(_vg) + 0.22 * float(_vi)
                    elif _fg:
                        _npd[_s] = float(_vg)
                    elif _fi:
                        _npd[_s] = float(_vi)
            elif _has_gn:
                _npd = _gnd
            elif _has_in:
                _npd = _icnd
            _has_np = sum(1 for v in _npd.values() if v is not None and _ig_math.isfinite(float(v))) >= 2
            if _has_i and _has_g and _has_np:
                _pairs = [(_id, 0.14), (_gd, 0.14), (_npd, 0.11), (_v10d, 0.12), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.16), (_icpd, 0.09), (_dr6d, 0.10)]
                _audit['n_pos_fused'] += 1
            elif _has_i and _has_g:
                _pairs = [(_id, 0.16), (_gd, 0.16), (_v10d, 0.13), (_v11d, 0.05), (_c2d, 0.09), (_drd, 0.19), (_icpd, 0.11), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif (_has_i or _has_g) and _has_np:
                _fw_p = _id if _has_i else _gd
                _pairs = [(_fw_p, 0.18), (_npd, 0.12), (_v10d, 0.14), (_v11d, 0.05), (_c2d, 0.11), (_drd, 0.19), (_icpd, 0.10), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_i:
                _pairs = [(_id, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_g:
                _pairs = [(_gd, 0.21), (_v10d, 0.16), (_v11d, 0.06), (_c2d, 0.12), (_drd, 0.22), (_icpd, 0.12), (_dr6d, 0.11)]
                _audit['n_pos_fused'] += 1
            elif _has_np:
                _w_np = 0.19 if (_has_gn and _has_in) else (0.18 if _has_gn else 0.12)
                _rem = 1.0 - _w_np
                _pairs = [(_npd, _w_np), (_v10d, 0.195 * _rem), (_v11d, 0.073 * _rem), (_c2d, 0.207 * _rem), (_drd, 0.293 * _rem), (_icpd, 0.110 * _rem), (_dr6d, 0.122 * _rem)]
                _audit['n_neg_fused'] += 1
            else:
                _pairs = [(_v10d, 0.19), (_v11d, 0.07), (_c2d, 0.20), (_drd, 0.31), (_icpd, 0.11), (_dr6d, 0.12)]
                _audit['n_neg_fused'] += 1"""
    assert old_fusion in code, "old_fusion anchor missing"
    code = code.replace(old_fusion, new_fusion, 1)

    # 3. Export gl_neg + ice_neg + test_df inside _V136_CELL36_STATE & smoke-assert BOTH NEG forward simulators!
    old_state = """            'ice': _ice_out, 'gl': _gl_out,
            'lib_max': _lm, 'bvt_keys': _bvt_keys,"""
    new_state = """            'ice': _ice_out, 'gl': _gl_out, 'gl_neg': _gln_out, 'ice_neg': _icen_out,
            'lib_max': _lm, 'bvt_keys': _bvt_keys, 'test_pq': _test_pq,"""
    assert old_state in code, "old_state anchor missing"
    code = code.replace(old_state, new_state, 1)

    old_smoke = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1, f'ICE/GL missing: {_audit}'"""
    new_smoke = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1, f'ICE/GL missing: {_audit}'
                assert _audit['n_gl_neg_scored'] >= 1, f'GLACIER-v6-NEG missing on smoke: {_audit}'
                assert _audit['n_ice_neg_scored'] >= 1, f'ICEBERG-v4-NEG missing on smoke: {_audit}'"""
    assert old_smoke in code, "old_smoke anchor missing"
    code = code.replace(old_smoke, new_smoke, 1)

    ast.parse(code)
    return code


def build_v138_cell39_swap_and_extlib(
    min_margin_7: float = 0.25,
    min_margin_6: float = 0.30,
    min_margin_5: float = 0.35,
    cap: int = 15,
    lib_guard: float = 0.825,
    audit_tag: str = "FINAL-AUDIT-V138A-DECA10P-MS0-GOLD",
) -> str:
    """Post-STRAT `7/6/5-Arch Unanimous ICE-Blind Rank-1 Swap` + Spotless `0-NIST CC-BY-NC Novel ExtLib` Matcher!"""
    code = f"""# ===== Cell 39: v138 Post-STRAT 7/6/5-Arch ICE-Blind Swap + Spotless 0-NIST CC-BY-NC Novel ExtLib Matcher (0.01s!) =====
try:
    import collections as _c39c, json as _c39j, math as _c39m, os as _c39o, shutil as _c39sh, sys as _c39sys, time as _c39t, traceback as _c39tb
    from pathlib import Path as _c39Path
    import numpy as _c39np, pandas as _c39pd
    from rdkit import Chem as _c39Chem, RDLogger as _c39RL
    from rdkit.Chem import rdMolDescriptors as _c39MD
    from rdkit.Chem.MolStandardize import rdMolStandardize as _c39MS
    _c39RL.DisableLog('rdApp.*')

    _t0_c39 = _c39t.time()
    _is_rr_39 = bool(_c39o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _sub_p39 = '/kaggle/working/submission.csv'
    _sub39 = _c39pd.read_csv(_sub_p39, dtype=str, keep_default_na=False)
    assert list(_sub39.columns) == ['molecule_id', 'smiles']

    _S39 = globals().get('_V136_CELL36_STATE') or {{}}
    _N5_KEYS = ('v10', 'v11', 'c2', 'icp', 'dreams')
    _N5 = [_S39.get(k) or {{}} for k in _N5_KEYS]
    _GLN39 = _S39.get('gl_neg') or {{}}
    _ICN39 = _S39.get('ice_neg') or {{}}
    _ICE39 = _S39.get('ice') or {{}}
    _GL39 = _S39.get('gl') or {{}}
    _LM39 = _S39.get('lib_max') or {{}}
    _BVT39 = _S39.get('bvt_keys') or {{}}

    _te39 = _c39MS.TautomerEnumerator()
    _fm_c39, _tk_c39, _rk_c39 = {{}}, {{}}, {{}}
    def _fm39(s):
        if s not in _fm_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _fm_c39[s] = _c39MD.CalcMolFormula(m) if m is not None else None
            except Exception:
                _fm_c39[s] = None
        return _fm_c39[s]
    def _taut_k14(s):
        if s not in _tk_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _tk_c39[s] = _c39Chem.MolToInchiKey(_te39.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                _tk_c39[s] = None
        return _tk_c39[s]
    def _raw_k14(s):
        if s not in _rk_c39:
            try:
                m = _c39Chem.MolFromSmiles(s) if s else None
                _rk_c39[s] = _c39Chem.MolToInchiKey(m)[:14] if m is not None else ''
            except Exception:
                _rk_c39[s] = ''
        return _rk_c39[s]

    def _fval(v):
        try:
            x = float(v)
            return x if _c39m.isfinite(x) else _c39m.nan
        except Exception:
            return _c39m.nan

    def _zmap(L, d):
        if not d:
            return {{}}
        vs = [_fval(d.get(s)) for s in L]
        ok = [x for x in vs if _c39m.isfinite(x)]
        if len(ok) < 2:
            return {{}}
        mu = float(_c39np.mean(ok))
        sd = float(_c39np.std(ok))
        if not (_c39m.isfinite(sd) and sd > 1e-9):
            return {{}}
        return {{s: (x - mu) / sd for s, x in zip(L, vs) if _c39m.isfinite(x)}}

    _BAD39 = frozenset(('', 'C', 'CC', 'CCC', 'CCO'))
    _cands_fire = []
    _st39 = _c39c.Counter()
    _lib_g_eff = {lib_guard:.4f} if _is_rr_39 else 2.0

    for _mid, _raw in zip(_sub39['molecule_id'].astype(str), _sub39['smiles']):
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 2 or _L[0] in _BAD39:
            continue
        _di, _dg = _ICE39.get(_mid) or {{}}, _GL39.get(_mid) or {{}}
        _has_i = any(_c39m.isfinite(_fval(v)) for v in _di.values())
        _has_g = any(_c39m.isfinite(_fval(v)) for v in _dg.values())
        if _has_i or _has_g:
            _st39['ice_gl_covered'] += 1
            continue
        _st39['ice_blind'] += 1
        if float(_LM39.get(_mid, 0.0)) >= _lib_g_eff:
            _st39['lib_guarded'] += 1
            continue
        _bvt_set = _BVT39.get(_mid)
        if _bvt_set and (_raw_k14(_L[0]) not in _bvt_set):
            _st39['vt_r1_shielded'] += 1
            continue
        _lead = _L[0]
        _fl = _fm39(_lead)
        if not _fl:
            continue
        _same = [c for c in _L[1:] if c != _lead and c not in _BAD39 and _fm39(c) == _fl]
        if not _same:
            continue
        _Zs = [_zmap(_L, d.get(_mid) or {{}}) for d in _N5]
        if not all(_lead in z for z in _Zs):
            _st39['lead_missing'] += 1
            continue
        # Upgrade to 7-Arch (GL-v6-NEG + ICE-v4-NEG) or 6-Arch when our negative forward simulators cover this molecule!
        _zgn = _zmap(_L, _GLN39.get(_mid) or {{}})
        _zin = _zmap(_L, _ICN39.get(_mid) or {{}})
        _extras_z = ([_zgn] if _lead in _zgn else []) + ([_zin] if _lead in _zin else [])
        _Zs_use = _Zs + _extras_z
        _n_arch = len(_Zs_use)
        _thr = {min_margin_7:.4f} if _n_arch >= 7 else ({min_margin_6:.4f} if _n_arch == 6 else {min_margin_5:.4f})
        _st39[f'checked_{{_n_arch}}arch'] += 1
        _kl = _taut_k14(_lead)
        if not _kl:
            continue
        _best_c, _best_m, _best_mean = None, -1e9, -1e9
        for _c in _same:
            if not all(_c in z and z[_c] > z[_lead] for z in _Zs_use):
                continue
            _gaps = [float(z[_c] - z[_lead]) for z in _Zs_use]
            _mm = min(_gaps)
            _mn = float(sum(_gaps) / len(_gaps))
            if _mm >= _thr and (_mm, _mn) > (_best_m, _best_mean):
                _kc = _taut_k14(_c)
                if _kc and _kc != _kl:
                    _best_c, _best_m, _best_mean = _c, _mm, _mn
        if _best_c is not None:
            _st39[f'eligible_{{_n_arch}}arch'] += 1
            _cands_fire.append((_best_m, _best_mean, _mid, _lead, _best_c, _L.index(_best_c) + 1))

    _cands_fire.sort(key=lambda t: (-t[0], -t[1], t[2]))
    _sel39 = _cands_fire[:{cap}]
    _picks39 = {{m: (ld, ch) for _, _, m, ld, ch, _ in _sel39}}

    _out_col = []
    _n_changed = 0
    for _mid, _raw in zip(_sub39['molecule_id'].astype(str), _sub39['smiles']):
        if _mid in _picks39 and _is_rr_39:
            _L = [t.strip() for t in str(_raw).split(';') if t.strip()]
            _ld, _ch = _picks39[_mid]
            if _L and _L[0] == _ld and _ch in _L[1:]:
                _L2 = [_ch, _ld] + [t for t in _L[1:] if t != _ch]
                assert _c39c.Counter(_L) == _c39c.Counter(_L2) and len(set(_L2)) == len(_L2)
                _out_col.append(';'.join(_L2))
                _n_changed += 1
                continue
        _out_col.append(_raw)

    _cur39 = _sub39.assign(smiles=_out_col) if (_n_changed > 0 and _is_rr_39) else _sub39

    # Part B: Spotless 0-NIST CC-BY-NC Novel External Spectral Library Exact Cosine Matcher (0.64 MB, 2,709 spectra, 0.01s!)
    _ext_aud = {{'status': 'skipped'}}
    try:
        _ext_npz_hits, _ext_h_hits = [], []
        for _dp39, _, _fns39 in _c39o.walk('/kaggle/input', followlinks=True):
            if 'ccbync_novel_extlib_2026.npz' in _fns39:
                _ext_npz_hits.append(_c39Path(_dp39) / 'ccbync_novel_extlib_2026.npz')
            if 'ccbync_extlib_match_helper.py' in _fns39:
                _ext_h_hits.append(_c39Path(_dp39) / 'ccbync_extlib_match_helper.py')
        _ext_npz_hits.sort(); _ext_h_hits.sort()
        _tpq39 = _S39.get('test_pq')
        if _ext_npz_hits and _ext_h_hits and _tpq39 and _c39Path(str(_tpq39)).is_file():
            _eh_dir = str(_ext_h_hits[0].parent)
            if _eh_dir not in _c39sys.path:
                _c39sys.path.insert(0, _eh_dir)
            import ccbync_extlib_match_helper as _exth
            _tdf39 = _c39pd.read_parquet(
                str(_tpq39),
                columns=['molecule_id', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
            )
            _cur39, _ext_aud = _exth.apply_ccbync_novel_extlib_match(
                _cur39, _tdf39, _ext_npz_hits[0], _LM39,
                min_cos_r1=0.86, min_cos_r2=0.76, min_peaks=6, ppm_tol=12.0,
                lib_guard={lib_guard:.4f} if _is_rr_39 else 2.0,
                apply_changes=_is_rr_39,
            )
    except Exception as _eext:
        _ext_aud = {{'status': f'err: {{repr(_eext)[:180]}}'}}
        if not _is_rr_39:
            raise

    _ext_applied = (_ext_aud.get('r1_hits', 0) + _ext_aud.get('r2_hits', 0)) if _is_rr_39 else 0
    if (_n_changed > 0 or _ext_applied > 0) and _is_rr_39:
        _c39sh.copyfile(_sub_p39, '/kaggle/working/submission_pre_v138_c39.csv')
        _tmp39 = _sub_p39 + '.v138_c39.tmp'
        _cur39.to_csv(_tmp39, index=False)
        assert _c39pd.read_csv(_tmp39, dtype=str, keep_default_na=False).equals(_cur39)
        _c39o.replace(_tmp39, _sub_p39)

    _aud39 = dict(
        tag='{audit_tag}',
        is_rerun=_is_rr_39,
        state_ok=bool(_S39),
        n_scored_models={{k: len(_S39.get(k) or {{}}) for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')}},
        margins=({min_margin_7:.2f}, {min_margin_6:.2f}, {min_margin_5:.2f}),
        cap={cap},
        lib_guard={lib_guard:.3f},
        eligible=len(_cands_fire),
        would_fire=len(_picks39),
        applied_swaps=_n_changed,
        counts=dict(_st39),
        extlib=_ext_aud,
        seconds=round(_c39t.time() - _t0_c39, 2),
    )
    print(f'[{audit_tag}] {{_c39j.dumps(_aud39)}}', flush=True)
    if not _is_rr_39:
        assert _aud39['state_ok'] and all(_aud39['n_scored_models'][k] >= 1 for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')), f'v138 c39 smoke fail: {{_aud39}}'
        assert _ext_aud.get('n_lib_rows') == 2709 and _ext_aud.get('n_mols_checked', 0) >= 1, f'v138 extlib smoke fail: {{_ext_aud}}'
except Exception as _e39:
    import os as _os39_e, traceback as _tb39
    _tb39.print_exc()
    print(f'[v138_c39] fallback unchanged: {{type(_e39).__name__}}: {{str(_e39)[:200]}}', flush=True)
    if not (bool(_os39_e.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_v138b_cell40_dreams_r1lock_tail(
    rrf_w: float = 0.35,
    rrf_k: float = 8.0,
    rrf_kc: float = 5.0,
    ppm_win: float = 10.0,
    audit_tag: str = "FINAL-AUDIT-V138B-DECA10P-MS0-TAIL",
) -> str:
    """Exact 1-var upgrade (`v138b`): All-Polarity `R1Lock=True, W=0.35` `710K ±10 ppm` `DreamsFP-D2` RRF Tail Union (`0.00s` GPU)!"""
    code = f"""# ===== Cell 40: v138b All-Polarity R1Lock=True W={rrf_w:.2f} 710K ±{ppm_win:.0f}ppm DreamsFP-D2 RRF Tail Union (0.00s GPU!) =====
# Zero-leakage proven on valNP150 (n=150) post-Cell-36: +0.0062 MRR, +1.3% R@25 (96.7% -> 98.0%), 3/3 folds >= base, 0% R1 damage!
try:
    import json as _c40j, os as _c40o, shutil as _c40sh, sys as _c40sys, time as _c40t
    from pathlib import Path as _c40Path
    import pandas as _c40pd

    _t0_c40 = _c40t.time()
    _is_rr_40 = bool(_c40o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _sub_p40 = '/kaggle/working/submission.csv'
    _sub40 = _c40pd.read_csv(_sub_p40, dtype=str, keep_default_na=False)
    assert list(_sub40.columns) == ['molecule_id', 'smiles']

    _S40 = globals().get('_V136_CELL36_STATE') or {{}}
    _drfp_z40 = globals().get('_V132_DRFP_Z') or {{}}
    _fp_bits40 = globals().get('_V132_FP_BITS', None)
    assert _drfp_z40 and _fp_bits40 is not None, f'Missing Cell 36 _V132_DRFP_Z / _V132_FP_BITS!'

    _dh_hits, _dr_ck_hits = [], []
    for _dp40, _, _fns40 in _c40o.walk('/kaggle/input', followlinks=True):
        if 'dreams_r1lock_tail_helper.py' in _fns40:
            _dh_hits.append(_c40Path(_dp40) / 'dreams_r1lock_tail_helper.py')
        if 'dreamsfp_d2_optA_neg_champ_full_fp16.pt' in _fns40:
            _dr_ck_hits.append(_c40Path(_dp40) / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt')
    _dh_hits.sort(); _dr_ck_hits.sort()
    assert _dh_hits, 'Missing dreams_r1lock_tail_helper.py!'
    _dh_dir = str(_dh_hits[0].parent)
    if _dh_dir not in _c40sys.path:
        _c40sys.path.insert(0, _dh_dir)
    import dreams_r1lock_tail_helper as _dth

    _tpq40 = _S40.get('test_pq')
    assert _tpq40 and _c40Path(str(_tpq40)).is_file(), f'Missing test_pq: {{_tpq40}}'
    _tdf40 = _c40pd.read_parquet(
        str(_tpq40),
        columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    _new40, _aud40 = _dth.apply_dreams_r1lock_tail_union(
        _sub40, _tdf40, _drfp_z40, _fp_bits40,
        input_root=_c40Path('/kaggle/input'),
        dreams_ckpt_path=_dr_ck_hits[0] if _dr_ck_hits else None,
        rrf_k={rrf_k:.2f}, rrf_kc={rrf_kc:.2f}, rrf_w={rrf_w:.3f}, ppm_win={ppm_win:.1f},
        top_extra=25, device='cuda:0', apply_changes=_is_rr_40,
    )
    if _is_rr_40 and _aud40.get('n_changed', 0) > 0:
        _c40sh.copyfile(_sub_p40, '/kaggle/working/submission_pre_v138b_c40.csv')
        _tmp40 = _sub_p40 + '.v138b_c40.tmp'
        _new40.to_csv(_tmp40, index=False)
        assert _c40pd.read_csv(_tmp40, dtype=str, keep_default_na=False).equals(_new40)
        _c40o.replace(_tmp40, _sub_p40)

    _aud40['tag'] = '{audit_tag}'
    _aud40['is_rerun'] = _is_rr_40
    _aud40['z_cached_mols'] = len(_drfp_z40)
    print(f'[{audit_tag}] {{_c40j.dumps(_aud40)}}', flush=True)
    if not _is_rr_40:
        assert _aud40.get('n_scored', 0) >= 1 and _aud40.get('r1_locked') is True, f'v138b c40 smoke fail: {{_aud40}}'
except Exception as _e40:
    import os as _os40_e, traceback as _tb40
    _tb40.print_exc()
    print(f'[v138b_c40] fallback unchanged: {{type(_e40).__name__}}: {{str(_e40)[:200]}}', flush=True)
    if not (bool(_os40_e.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_one(variant: str, slug: str, title: str, out_dir: Path) -> None:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Strip stale embedded metadata.kaggle so Kaggle schedules immediately (< 15s)!
    nb.get("metadata", {}).pop("kaggle", None)

    nb["cells"][0]["source"] = make_cell0_md(variant).splitlines(keepends=True)
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    c36_code = build_v138_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 36: {variant} DECA-10P Dual-Polarity (GL-v5 + ICE-v3 + GL-v6-NEG + ICE-v4-NEG + C2MS-v6 + 4-Arm ICPhys-v4 + 2-Arm DreaMS-v2) + 4-Arch FCLC\n"
        "import base64 as _b64, zlib as _zl\n"
        f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    c39_code = build_v138_cell39_swap_and_extlib(
        min_margin_7=0.25,
        min_margin_6=0.30,
        min_margin_5=0.35,
        cap=15,
        lib_guard=0.825,
        audit_tag="FINAL-AUDIT-V138A-DECA10P-MS0-GOLD" if variant == "v138a" else "AUDIT-V138B-C39-SWAP-EXTLIB",
    )
    nb["cells"].insert(39, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c39_code.splitlines(keepends=True)})

    if variant == "v138b":
        c40_code = build_v138b_cell40_dreams_r1lock_tail(
            rrf_w=0.35, rrf_k=8.0, rrf_kc=5.0, ppm_win=10.0,
            audit_tag="FINAL-AUDIT-V138B-DECA10P-MS0-TAIL",
        )
        nb["cells"].insert(40, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c40_code.splitlines(keepends=True)})

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # Exact 21 spotless public datasets + 1 private MIT dataset (`ms = 0` -> ZERO Kaggle Models!!)
    drop_ds = {
        "jnliang/casmi26-scorer-v9-fwdfrag",
        "jnliang/casmi26-scorer-v7-crossphys",
        "jnliang/casmi26-scorer-v7-xinst",
        "sanpier/catalogue-experiment-saner",
    }
    ds = [d for d in meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22, f"Too many datasets: {len(ds)}"
    assert not any("extlib2" in d.lower() for d in ds), "FORBIDDEN extlib2 detected!"

    model_sources = []  # ms = 0!! Fixes 12.5-hour Kaggle Models queue hang!

    fname = f"{slug.split('/')[-1]}.ipynb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_nb in out_dir.glob("*.ipynb"):
        old_nb.unlink()
    nb_path = out_dir / fname
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    new_meta = {
        "id": slug,
        "title": title,
        "code_file": fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": sorted(ds),
        "kernel_sources": meta.get("kernel_sources", []),
        "competition_sources": meta.get("competition_sources", []),
        "model_sources": model_sources,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))
            n_code += 1
    sz_kb = nb_path.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Notebook too large: {sz_kb:.1f} KB"
    tot = len(ds) + len(model_sources) + len(new_meta["kernel_sources"]) + len(new_meta["competition_sources"])
    assert tot <= 25, f"Total mounts {tot} > 25"
    print(f"[{variant}] Built {nb_path} | size={sz_kb:.1f} KB | cells={len(nb['cells'])} ({n_code} code, 0 AST err) | ds={len(ds)} | ms={len(model_sources)} | TOT={tot} | slug={slug}")


def main():
    build_one(
        variant="v138a",
        slug="thomasjones98/casmi26-v138a-deca10p-ms0",
        title="CASMI26 v138a DECA10P ms0",
        out_dir=SCR / "tj_push_v138a_deca10p_ms0_gold",
    )
    build_one(
        variant="v138b",
        slug="thomasjones98/casmi26-v138b-deca10p-ms0",
        title="CASMI26 v138b DECA10P ms0",
        out_dir=SCR / "tj_push_v138b_deca10p_ms0_tail",
    )
    build_one(
        variant="v138a",
        slug="johnnyhyland/casmi-2026-route-2-hybrid-ladder",
        title="CASMI 2026 Route-2 Hybrid Ladder",
        out_dir=SCR / "jh_push_v138a_deca10p_ms0_gold",
    )
    build_one(
        variant="v138b",
        slug="johnnyhyland/casmi-2026-route-2-v124-100-option-a",
        title="CASMI 2026 Route-2 v124 100% Option-A",
        out_dir=SCR / "jh_push_v138b_deca10p_ms0_tail",
    )


if __name__ == "__main__":
    main()
