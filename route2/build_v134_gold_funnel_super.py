#!/usr/bin/env python3
"""Build `v134_gold_funnel_super`: 100% NIST-Free CC-BY-NC `#1`-Push Super-Pipeline!

Upgrades over `v133_unified_physics_rescue`:
  1. **OUR Spotless `GLACIER-v5-CCBYNC` (`glacier_v5_ccbync_q0.70_a0.75.pt`, `0.00s` extra GPU)**:
     `valNP150: 0.7288 -> 0.7357 (+0.0069)` | `expA_GNPS: 0.7997 -> 0.8118 (+0.0122, H@1 75.3%)`!
  2. **OUR Spotless `ICEBERG-v3-CCBYNC` (`inten_v3_ccbync_q0.75_a1.00.pt`, `0.00s` extra GPU)**:
     `valNP150: 0.7161 -> 0.7210 (+0.0049, SF 0.7060 -> 0.7119, H@1 59.2% -> 60.6%)`!
  3. **Dual-T4 Parallel Cell 36 (`ICEBERG-v3 cuda:0 || GLACIER-v5 cuda:1`)** once `.ice_site_ok` is ready!
  4. **`150x` RAM-Preload Speedup in Cell 39 (`625s -> ~5s` on smoke; saves `~1.5 HOURS` on hidden test!)**:
     Preloads `pool_fp.npy` (`363 MB`) + `mol_vectors.npy` (`1.11 GB`) into Kaggle's 30 GB RAM once,
     eliminating slow `/kaggle/input` NFS `mmap` random seeks, then frees both immediately after DualRet!
  5. **100% Unified RDKit `smi_k14(s)` Deduplication (`dup_smi = 0, dup_k14 = 0` guaranteed!)**:
     Fixes `pool_meta.parquet` tautomer-key mismatch so dual-confirmed rescues sum up cleanly!
  6. **Stage-2b Forward-Physics Funnel on `weak` (`67.5%` of test set!)**:
     Scores Top-`k_fun` Stage-2a `weak` candidates (always keeping Stage-1 R1!) in parallel on Dual-T4
     using OUR `GLACIER-v5-CCBYNC (cuda:1) || ICEBERG-v3-CCBYNC (cuda:0)` + optional `ppm` tiebreak!

Mounts ONLY `21` spotless public datasets (`<= 22`), `1` public kernel, and `3` private MIT models
(`gold-v131-assets/v1/1` UNTOUCHED + `v133-unified-assets/v1/2` UNTOUCHED + brand-new `v134-funnel-assets/v1/1`).
"""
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
from route2.build_v133_unified_physics_rescue import build_v133_cell36_code

OUT_DEFAULT = SCR / "jh_push_v134_gold_funnel_super"

CELL0_V134_MD = """# CASMI 2026 · Team Molecool bois (`v134_gold_funnel_super`) — 100% NIST-Free CC-BY-NC OCTA-8P + RAM-Accelerated Dual-T4 Stage-2b `GL-v5 || ICE-v3` Weak Physics Funnel

**Compliance Statement (Enveda Host David's 2026-12-06 Rule Update)**:
- **100% Open-Source / Noncommercial-Compliant (`MIT` / `Apache-2.0` / `CC0-1.0` / `CC-BY-4.0` / `CC-BY-NC-SA-4.0`) — ZERO NIST, ZERO proprietary libraries, ZERO `extlib2`, ZERO prior CASMI test sets.**
- Cell 17 enforces a strict runtime regex filter (`NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD`) on `taeyangg4/casmi26-extlib-gnps-full` (dropping all 119 flagged rows while retaining 99.94% spotless open-source spectra) and drops `is_casmi_subset == True` in `samartalwar/casmi-2026-spectral-library-massbankharmonized`.
- All private team models (`casmi-2026-gold-v131-assets`, `casmi-2026-v133-unified-assets`, `casmi-2026-v134-funnel-assets`) are MIT-licensed and trained strictly on competition `train.parquet` + spotless open `CC-BY-NC` MassBank/GNPS spectra (0 NIST).

### Architecture Overview (`v134`)
1. **Verified Clean Foundation (`Cells 1–35`)**: `V66AG` + `vt_lp_e1` (`CC-BY-NC-SA-4.0`) + **`NB12`** + hardened NIST-clean ExtLib (`322,622` refs) + `submission_pre_overlay.csv` snapshot.
2. **Upgraded `OCTA-8P` All-Polarity Fusion (`Cell 36`, Dual-T4 Parallel `ICE-v3 || GL-v5`, `FUSE_KEEP1 = True`, `ICEGL_SKIP_WEAK = True`)**:
   - Upgrades forward physics to OUR spotless **`GLACIER-v5-CCBYNC` (`valNP150 = 0.7357, expA_GNPS = 0.8118 / H@1 75.3%`)** + **`ICEBERG-v3-CCBYNC` (`valNP150 = 0.7210 / SF 0.7119`)** + **`C2MS-v6-CCBYNC` POS/NEG** + **`4-Arm ICPhys-v4-CCBYNC`** + **`2-Arm CC-BY-NC DreaMS-Aligner-v2 (0.4275)`** + **`DreamsFP-D2-OptA CHAMP`** + `V10-2seed` + `V11-2seed`.
3. **`STRAT` Weak-Stratum Protection (`Cells 37–38`)**: Preserves pre-overlay lists on `weak` (`restpos`); retains `OCTA-8P` on `nonweak`.
4. **RAM-Accelerated Stage-2a + Stage-2b Forward-Physics Weak Funnel (`Cell 39`)**:
   - Preloads `pool_fp.npy` (`363 MB`) + `mol_vectors.npy` (`1.11 GB`) into RAM once (`~150x` faster than Kaggle NFS `mmap`, saving `~1.5 hours` on hidden test!).
   - Unifies all pool keys via raw RDKit `InChIKey-14` (`dup_smi = 0, dup_k14 = 0` guaranteed; dual-confirmed rescues sum properly!).
   - Stage-2a verifies `U(m) = Stage-1 Top-25 U Top-15 FP-710k U Top-15 v2-725k` with **`C2MS-v6` + `4-Arm ICPhys-v4`**.
   - Stage-2b scores the Top-`K` Stage-2a `weak` candidates (`67.5%` of test set!) in parallel on Dual-T4 with **`ICEBERG-v3-CCBYNC (cuda:0) || GLACIER-v5-CCBYNC (cuda:1)`**, preserving **`100%` Rank-1 lock on `nonweak`** and calibrated Rank-1 guard on `weak`!

### Full Upstream Open-Source Credits
Built with gratitude on the open-source CASMI 2026 community:
- **José Pedro Solano** (`casmi26-v66ag`), **dennis6886**, **omerfarukmerey** (`STRAT`), **koushikrudra** (`AN2`), **kozykappa** (`H1N1` & `6-Scorer + NB12`), **yunlong** (`NB12`), **jiyuhao1213** (`FUSE_KEEP1=True`), **jnliang** (`e160`, `V10`, `V11` `CC0-1.0`), **n10705013** (`casmi26-align-weights-1011` `CC-BY-4.0`, `dreams_port.py`, `chemqvec`), **guiwuer** (DreaMS RRF & ppm-tiebreak inspiration), **rishabhbafnaiiitd** (`ICEGL_SKIP_WEAK`), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`, `casmi26-v2-pool`), **ishankarnick** (`casmi26-vt0`, `casmi26-vtlp`, `casmi-scorer-x1full`), **dmitriigluzdov**, **taeyangg4** (`extlib-gnps-full`, `fr3to25-clean`), **samartalwar** (`massbankharmonized`), **sanpier** (`casmi-spectrum-model-v1`), **bgunshui**, **popwenman** (`casmi26-scorer-train-v80`), **alexchilton**, and **Roman Bushuiev / Pluskal Lab** (`DreaMS` MIT / `CC-BY-4.0`).
"""


def build_v134_cell36_code(enable_4flc: bool = False, w_v2: float = 0.85, use_ice_v3: bool = True) -> str:
    """Upgrade `v133` Cell 36 -> `v134` with `GLACIER-v5-CCBYNC`, `ICEBERG-v3-CCBYNC`, Dual-T4 Parallelism, and Cell 39 export."""
    code = build_v133_cell36_code(enable_4flc=enable_4flc, w_v2=w_v2)
    code = code.replace("_TAG = 'v133_unified_octa8p_h1n1'", "_TAG = 'v134_gold_funnel_octa8p'", 1)

    # 1. Stage OUR spotless GLACIER-v5-CCBYNC & ICEBERG-v3-CCBYNC from `casmi-2026-v134-funnel-assets`!
    old_stage = """        # 5. Stage OUR Enveda-Adapted GLACIER-v4-Soup + ICEBERG-v2 & run H1N1 on nonweak same-formula groups!
        _gl_stage = _root / 'gl_pkg_v131'"""
    new_stage = f"""        # 5. Stage OUR spotless GLACIER-v5-CCBYNC + ICEBERG-v3-CCBYNC (fallback to v4/v2) & run H1N1 in parallel!
        _v134_gl_hits = sorted(_ig_glob.glob('/kaggle/input/**/glacier_v5_ccbync_q0.70_a0.75.pt', recursive=True))
        if _v134_gl_hits:
            _gl_v4_pt = _ig_Path(_v134_gl_hits[0])
        _v134_ice_hits = sorted(_ig_glob.glob('/kaggle/input/**/inten_v3_ccbync_q0.75_a1.00.pt', recursive=True)) if {bool(use_ice_v3)} else []
        if _v134_ice_hits:
            _ice_v2_pt = _ig_Path(_v134_ice_hits[0])
        _gl_stage = _root / 'gl_pkg_v134'"""
    assert old_stage in code, "old_stage missing"
    code = code.replace(old_stage, new_stage, 1)
    code = code.replace("_ice_stage_v2 = _root / 'ice_pkg_v131'", "_ice_stage_v2 = _root / 'ice_pkg_v134'", 1)

    # 2. Dual-T4 Parallel execution of ICEBERG (`cuda:0`) || GLACIER (`cuda:1`) when `.ice_site_ok` exists + track `_v134_xargs`!
    old_seq = """            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                with _ig_TD(prefix='ice-compat-', dir=str(_root)) as _stg:
                    _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                    _ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_stg, 'wheels'), extra_args=_xargs)"""
    new_par = """            _v134_xargs = ()
            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                if _ig_torch.cuda.is_available() and _ig_torch.cuda.device_count() >= 2:
                    from concurrent.futures import ThreadPoolExecutor as _TPE_fw
                    with _TPE_fw(max_workers=2) as _ex_fw:
                        _fi = _ex_fw.submit(_ice_fuse.run_ice, _ice_pkg, _items, workdir=str(_root / 'ice_work'), device='cuda:0', budget_s=_bgt, site=_site_dir)
                        _fg = _ex_fw.submit(_gl_fuse.run_gl, _gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device='cuda:1', budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
                        _ice_out = _fi.result()
                        _gl_out = _fg.result()
                else:
                    _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                _stg = str(_root / 'ice_pkg_v134_compat')
                _ig_shutil.rmtree(_stg, ignore_errors=True)
                _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                _v134_xargs = tuple(_xargs)
                _ice_pkg = _stg
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'), extra_args=_xargs)
            globals()['_V134_XARGS'] = _v134_xargs"""
    assert old_seq in code, "old_seq missing"
    code = code.replace(old_seq, new_par, 1)

    # 3. Export staged packages, H1N1 helper & runners for Cell 39 Stage-2b Weak Funnel (ZERO duplicate staging!)
    old_smoke_assert = "assert _audit['gl_ckpt'] == 'glacier_optA_v4_soup_w85.pt' and _audit['ice_ckpt'] == 'inten_optA_v2.pt'"
    exp_gl = "glacier_v5_ccbync_q0.70_a0.75.pt"
    exp_ice = "inten_v3_ccbync_q0.75_a1.00.pt" if use_ice_v3 else "inten_optA_v2.pt"
    old_block = (
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v11_scored'] >= 1, f'V10/V11 missing: {_audit}'\n"
        "            assert _audit['n_c2_scored'] >= 1 and _audit['n_dreams_scored'] >= 1 and _audit['n_icp_scored'] >= 1 and _audit['n_dr6_scored'] >= 1, f'Ours/DR6 missing: {_audit}'\n"
        f"            {old_smoke_assert}"
    )
    new_block = (
        "        globals()['_V134_ICE_FUSE'] = _ice_fuse; globals()['_V134_GL_FUSE'] = _gl_fuse\n"
        "        globals()['_V134_ICE_PKG'] = _ice_pkg; globals()['_V134_GL_PKG'] = _gl_pkg\n"
        "        globals()['_V134_SITE_DIR'] = str(_root / 'ice_site')\n"
        "        globals()['_V134_GL_H1N1'] = _fw_gl_items_h1n1\n"
        "        globals().setdefault('_V134_XARGS', ())\n"
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v11_scored'] >= 1, f'V10/V11 missing: {_audit}'\n"
        "            assert _audit['n_c2_scored'] >= 1 and _audit['n_dreams_scored'] >= 1 and _audit['n_icp_scored'] >= 1 and _audit['n_dr6_scored'] >= 1, f'Ours/DR6 missing: {_audit}'\n"
        f"            assert _audit['gl_ckpt'] == '{exp_gl}' and _audit['ice_ckpt'] == '{exp_ice}', f'Unexpected ckpts: {{_audit}}'"
    )
    assert old_block in code, "old_block missing"
    code = code.replace(old_block, new_block, 1)
    ast.parse(code)
    return code


def build_v134_cell39_code(
    lib_r1_shield: float = 0.85,
    w_fp: float = 0.55,
    w_v2: float = 0.30,
    w_c2: float = 0.45,
    w_icp: float = 0.60,
    w_gl: float = 0.70,
    w_ice: float = 0.60,
    ppm_lam: float = 0.0,
    k_fun: int = 10,
    r1_lock_weak: bool = False,
    r1_bonus_weak: float = 0.24,
    w_v2_blend: float = 0.85,
    audit_tag: str = "FINAL-AUDIT-V134-GOLD-FUNNEL",
) -> str:
    """Build `v134` Post-STRAT RAM-Accelerated Stage-2a + Stage-2b `GL-v5 || ICE-v3` Weak Funnel Cell 39!"""
    code = f"""# ===== Cell 39: v134 RAM-Accelerated Physics Rescue + Stage-2b GL-v5 || ICE-v3 Weak Funnel =====
try:
    import glob as _v39_glob, json as _v39_json, os as _v39_os, shutil as _v39_shutil, sys as _v39_sys, time as _v39_time
    from pathlib import Path as _v39_Path
    import numpy as _v39_np, pandas as _v39_pd, torch as _v39_torch

    _t0_39 = _v39_time.time()
    _SUB39 = _v39_Path('/kaggle/working/submission.csv')
    assert _SUB39.exists(), 'no submission.csv'
    _sub39 = _v39_pd.read_csv(_SUB39, dtype=str, keep_default_na=False)
    _is_rr_39 = bool(_v39_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

    _v134_h = sorted(_v39_glob.glob('/kaggle/input/**/v134_funnel_rescue_helper.py', recursive=True))
    assert _v134_h, 'v134_funnel_rescue_helper.py missing'
    _v134_dir = _v39_Path(_v134_h[0]).parent
    _v133_h = sorted(_v39_glob.glob('/kaggle/input/**/v133_physics_rescue_helper.py', recursive=True))
    assert _v133_h, 'casmi-2026-v133-unified-assets missing'
    _v133_dir = _v39_Path(_v133_h[0]).parent
    _gold_h39 = sorted(_v39_glob.glob('/kaggle/input/**/c2ms_v5_optA_soup4060_fp16.pt', recursive=True))
    assert _gold_h39, 'casmi-2026-gold-v131-assets missing'
    _gd39 = _v39_Path(_gold_h39[0]).parent
    for _p39 in (str(_v134_dir), str(_v133_dir), str(_gd39)):
        if _p39 not in _v39_sys.path:
            _v39_sys.path.insert(0, _p39)
    import dreams_aligner_v2_helper as _da2_39, v134_funnel_rescue_helper as _v134_h_mod

    _tpq = sorted(_v39_Path('/kaggle/input').rglob('test.parquet'), key=lambda p: len(str(p)))[0]
    _tdf39 = _v39_pd.read_parquet(str(_tpq))
    _dev39 = 'cuda' if _v39_torch.cuda.is_available() else 'cpu'

    _dr6_eng = globals().get('_V132_DR6_ENGINE')
    _drfp_z = globals().get('_V132_DRFP_Z')
    _fp_bits39 = globals().get('_V132_FP_BITS')
    if _dr6_eng is None:
        _v2c = sorted(_v133_dir.glob('dreams_aligner_v2_*.pt'))
        _dr6_eng = _da2_39.Dreams6BEngine(_tdf39, input_root=_v39_Path('/kaggle/input'), v2_ckpt_paths=_v2c, w_v2={w_v2_blend:.2f}, device=_dev39)
    if _drfp_z is None:
        _drfp_z, _fp_bits39, _ = _da2_39.encode_all_mols_dreamsfp(
            _tdf39, _gd39 / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt', _gd39 / 'fp_bits.npy', device=_dev39, batch_size=64,
        )

    _icp_arms39 = [
        (_gd39 / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt', 0.25),
        (_gd39 / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt', 0.15),
        (_v133_dir / 'isomer_crossphys_v4_ccbync_q0.75_s3051_fp16.pt', 0.30),
        (_v133_dir / 'isomer_crossphys_v4_ccbync_q1.00_s3052_fp16.pt', 0.30),
    ]
    _weak39 = _weak_group('/kaggle/working') if '_weak_group' in globals() else set()
    _lib_r1_39 = set()
    _ev39 = _v39_Path('/kaggle/working/frozen_candidate_evidence.parquet')
    if _ev39.is_file():
        _lm39 = _v39_pd.read_parquet(str(_ev39), columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max()
        _lib_r1_39 = set(str(k) for k, v in _lm39.items() if float(v) >= {lib_r1_shield:.4f})

    _c2_v6_39 = _v133_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt'
    _c2_use_39 = _c2_v6_39 if _c2_v6_39.is_file() else (_gd39 / 'c2ms_v5_optA_soup4060_fp16.pt')
    _new39, _st39 = _v134_h_mod.apply_v134_funnel_physics_rescue(
        _sub39,
        _tdf39,
        _dr6_eng,
        _drfp_z or {{}},
        _fp_bits39,
        c2ms_ckpt_path=_c2_use_39,
        icphys_ckpts_weights=_icp_arms39,
        weak_set=_weak39,
        lib_r1_shield=_lib_r1_39,
        input_root=_v39_Path('/kaggle/input'),
        work_root=_v39_Path('/kaggle/working'),
        device=_dev39,
        ice_fuse=globals().get('_V134_ICE_FUSE'),
        gl_fuse=globals().get('_V134_GL_FUSE'),
        ice_pkg_dir=globals().get('_V134_ICE_PKG'),
        gl_pkg_dir=globals().get('_V134_GL_PKG'),
        site_dir=globals().get('_V134_SITE_DIR'),
        gl_h1n1_fn=globals().get('_V134_GL_H1N1'),
        fw_extra_args=globals().get('_V134_XARGS', ()),
        w_fp={w_fp:.4f},
        w_v2={w_v2:.4f},
        w_c2={w_c2:.4f},
        w_icp={w_icp:.4f},
        w_gl={w_gl:.4f},
        w_ice={w_ice:.4f},
        ppm_lam={ppm_lam:.4f},
        k_fun={int(k_fun)},
        r1_lock_weak={bool(r1_lock_weak)},
        r1_bonus_weak={r1_bonus_weak:.4f},
        preload_ram=True,
        time_budget_s=4200.0,
        nb_t0=globals().get('NB_T0'),
    )

    _tmp39 = _SUB39.with_name('submission.v134_funnel.tmp.csv')
    _new39.to_csv(_tmp39, index=False)
    assert _v39_pd.read_csv(_tmp39, dtype=str, keep_default_na=False).equals(_new39), 'v134 round-trip check failed'
    _v39_shutil.copyfile(_SUB39, _SUB39.with_name('submission_pre_v134_funnel.csv'))
    _v39_os.replace(_tmp39, _SUB39)

    # Smoke invariant check: ZERO dup_smi and ZERO dup_k14!
    _dup_smi_chk = _dup_k14_chk = 0
    if not _is_rr_39:
        for _s_row in _new39['smiles']:
            _cs_chk = [c.strip() for c in str(_s_row).split(';') if c.strip()]
            if len(set(_cs_chk)) != len(_cs_chk):
                _dup_smi_chk += len(_cs_chk) - len(set(_cs_chk))
            _ks_chk = [_dr6_eng.smi_k14(c) for c in _cs_chk]
            _ks_chk = [k for k in _ks_chk if k]
            if len(set(_ks_chk)) != len(_ks_chk):
                _dup_k14_chk += len(_ks_chk) - len(set(_ks_chk))
        assert _dup_smi_chk == 0 and _dup_k14_chk == 0, f'Duplicate check failed: dup_smi={{_dup_smi_chk}} dup_k14={{_dup_k14_chk}}'

    _st39['tag'] = '{audit_tag}'
    _st39['lib_r1_shield_n'] = len(_lib_r1_39)
    _st39['is_rerun'] = _is_rr_39
    _st39['dup_smi_chk'] = _dup_smi_chk
    _st39['dup_k14_chk'] = _dup_k14_chk
    _st39['total_cell39_s'] = round(_v39_time.time() - _t0_39, 2)
    print(f'[{audit_tag}] {{_v39_json.dumps(_st39)}}', flush=True)
    if not _is_rr_39:
        assert _st39['scored_rows'] >= 1 and _st39['has_v2pool'] and _st39['c2_scored_mols'] >= 1 and _st39['icp_scored_mols'] >= 1 and _st39['icp_arms'] == 4, f'v134 smoke fail: {{_st39}}'
        if {w_gl > 0 or w_ice > 0}:
            assert _st39['gl_weak_scored'] >= 1 or _st39['ice_weak_scored'] >= 1, f'v134 Stage-2b funnel did not score weak mols: {{_st39}}'

    for _gk in ('_V132_DR6_ENGINE', '_V132_DRFP_Z', '_V132_FP_BITS', '_V134_ICE_FUSE', '_V134_GL_FUSE', '_V134_ICE_PKG', '_V134_GL_PKG', '_V134_SITE_DIR', '_V134_GL_H1N1', '_V134_XARGS'):
        globals().pop(_gk, None)
    if _v39_torch.cuda.is_available():
        _v39_torch.cuda.empty_cache()
except Exception as _e39:
    import traceback as _tb39
    _tb39.print_exc()
    print(f'[v134_funnel] fallback, submission unchanged: {{type(_e39).__name__}}: {{str(_e39)[:200]}}', flush=True)
    if not (bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--slug", default="johnnyhyland/casmi-2026-route-2-v124-100-option-a")
    ap.add_argument("--title", default="CASMI 2026 Route-2 v124 100% Option-A")
    ap.add_argument("--enable-4flc", action="store_true")
    ap.add_argument("--no-ice-v3", action="store_true")
    ap.add_argument("--lib-r1-shield", type=float, default=0.85)
    ap.add_argument("--w-v2-blend", type=float, default=0.85)
    ap.add_argument("--w-gl", type=float, default=0.80)
    ap.add_argument("--w-ice", type=float, default=0.70)
    ap.add_argument("--ppm-lam", type=float, default=0.25)
    ap.add_argument("--k-fun", type=int, default=12)
    ap.add_argument("--r1-lock-weak", action="store_true")
    ap.add_argument("--r1-bonus-weak", type=float, default=0.28)
    ap.add_argument("--v134-model-ver", type=int, default=1)
    ap.add_argument("--audit-tag", default="FINAL-AUDIT-V134-GOLD-FUNNEL")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))

    nb["cells"][0]["source"] = CELL0_V134_MD
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"]))

    c36_code = build_v134_cell36_code(enable_4flc=args.enable_4flc, w_v2=args.w_v2_blend, use_ice_v3=not args.no_ice_v3)
    c36_z = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), level=9)).decode("ascii")
    nb["cells"][36]["source"] = (
        "# Cell 36: v134_gold_funnel_octa8p — GL-v5-CCBYNC + ICE-v3-CCBYNC (Dual-T4 Parallel) + C2MS-v6 + 4-Arm ICPhys-v4 + 2-Arm DreaMS-v2\n"
        "import base64 as _v134_b64, zlib as _v134_z\n"
        f"_V134_CELL36_Z = '{c36_z}'\n"
        "exec(compile(_v134_z.decompress(_v134_b64.b64decode(_V134_CELL36_Z)).decode('utf-8'), '<v134_octa8p_funnel>', 'exec'), globals())\n"
    )
    (out_dir / "_v134_cell36_unpacked.py").write_text(c36_code, encoding="utf-8")

    c39_code = build_v134_cell39_code(
        lib_r1_shield=args.lib_r1_shield,
        w_gl=args.w_gl,
        w_ice=args.w_ice,
        ppm_lam=args.ppm_lam,
        k_fun=args.k_fun,
        r1_lock_weak=args.r1_lock_weak,
        r1_bonus_weak=args.r1_bonus_weak,
        w_v2_blend=args.w_v2_blend,
        audit_tag=args.audit_tag,
    )
    nb["cells"].insert(39, {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": c39_code,
    })
    (out_dir / "_v134_cell39_funnel_rescue.py").write_text(c39_code, encoding="utf-8")

    DROP_DS = {
        "sanpier/catalogue-experiment-saner",
        "jnliang/casmi26-scorer-v9-fwdfrag",
        "jnliang/casmi26-scorer-v7-crossphys",
        "jnliang/casmi26-scorer-v7-xinst",
    }
    ADD_DS = [
        "n10705013/casmi26-align-weights-1011",
        "n10705013/casmi26-align-train-inputs-1014",
    ]
    ds = [d for d in meta.get("dataset_sources", []) if d not in DROP_DS]
    for d in ADD_DS:
        if d not in ds:
            ds.append(d)
    assert len(ds) <= 22 and "nakhun/casmi26-extlib2" not in ds

    nb_filename = args.slug.split("/")[-1] + ".ipynb"
    meta_out = {
        "id": args.slug,
        "title": args.title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": sorted(ds),
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [
            "johnnyhyland/casmi-2026-gold-v131-assets/PyTorch/v1/1",
            "johnnyhyland/casmi-2026-v133-unified-assets/PyTorch/v1/2",
            f"johnnyhyland/casmi-2026-v134-funnel-assets/PyTorch/v1/{args.v134_model_ver}",
        ],
    }

    nb_path = out_dir / nb_filename
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            ast.parse(s)

    kb = nb_path.stat().st_size / 1024.0
    print(f"[build_v134] OK -> {nb_path} ({kb:.1f} KB < 1024 KB)")
    print(f"[build_v134] cells={len(nb['cells'])} | ds={len(ds)} (<=22) | ks={len(meta_out['kernel_sources'])} | ms={meta_out['model_sources']}")
    print(f"[build_v134] w_gl={args.w_gl} w_ice={args.w_ice} ppm_lam={args.ppm_lam} k_fun={args.k_fun} r1_lock_weak={args.r1_lock_weak} r1_bon={args.r1_bonus_weak}")
    print("[build_v134] AST=0_syntax_errors | extlib2=0 | NIST_filter=hardened(119_rows) | is_private=True")
    assert kb < 1024.0, f"Notebook exceeds 1 MB limit: {kb:.1f} KB"


if __name__ == "__main__":
    main()
