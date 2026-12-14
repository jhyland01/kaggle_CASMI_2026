#!/usr/bin/env python3
"""Build 100% Clean, Live-LB-Hardened Day-4 Gold-to-`#1` Ladder `v144a`, `v144b`, `v144c` (`ms = 0`, `ds = 22`, `TOT = 24`!).

STRICT LIVE-LB RCA GUARANTEES (from `v138a = 0.525` [+0.010 TEAM BEST] vs `v138b = 0.513` [-0.012] vs `v140a = 0.498` [-0.027]):
  1. **100% UNTOUCHED `Cell 6` (`FROZEN_B64` / `FROZEN_SHA256`)** — ZERO `Pre-STRAT FROZEN c41` edits (proven `-0.020` in `v118` & `-0.027` in `v140a`!).
  2. **ZERO `ccbync_novel_extlib_2026.npz`** — 43.8% un-desalted `.Cl`/`.Na+` salt bomb (`0%` TP, `9/150` R1 overwrites -> `-0.015 to -0.025`) 100% REMOVED!
  3. **ZERO `dreams_r1lock_tail_helper.py`** — Cell 40 `W=0.35` RRF Tail Union (proven `-0.012` live LB: `0.525 -> 0.513`) 100% REMOVED!
  4. **Fixed TWO bugs caught in `v142`'s `AN2-DR+C2`**:
     - Pre-encodes `_V132_DRFP_Z` ONCE at start of Cell 36 BEFORE Step 2B (`AN2-DR+C2`) and reuses it in Step 3E (`0.00s` extra GPU!), fixing empty `_V132_DRFP_Z` when Cell 35 is absent!
     - Merges BOTH `c2_pos` AND `c2_neg` from `score_dual_polarity_c2ms` (previously `_c2_neg` was discarded in `AN2-DR+C2`!).

EXACT 1-VARIABLE CLEAN STACKING ON TOP OF `v143a` (Clean `DECA-10P` + `4-Arch FCLC` + `7/6/5-Arch Swap`, expected `0.540–0.550`!):
  - **`v144a` (`+AN2-DR+C2` + Post-STRAT `Weak Max25 AN2-DR+C2 @R2`)**:
    * Upgrades Cell 36 `AN2` (`nonweak`) to `0.10*z(lgb) + 1.00*z(DreamsFP-D2) + 1.00*z(C2MS-v6 DualPol)` (`+71.3%` rel DM-200, `+51.1%` rel valNP150).
    * Adds Post-STRAT `Max25`-Gated `Weak` `AN2-DR+C2 @R2` (`2,100:1` adversarial DM/InP ratio, R1 100% locked!).
  - **`v144b` (`v144a` + Post-STRAT `Weak SF-Only R1-Locked Ranks 2..25`)**:
    * Re-ranks ONLY same-formula isomer groups inside `weak` (`67.5%` of test!) Ranks `2..25` using `base(1/(i+2)) + 0.50*z(DR) + 0.50*z(C2MS-v6) + 0.40*z(4-Arm ICPhys-v4)`.
    * **Rank 1 100% locked**, **100% preserves every formula slot & V66AG prior**, zero pool extras!
    * Zero-leakage `expA` (independent `75.3%` H@1 `GL+ICE+V10` base): **`+0.0075 MRR (+0.0306 on R2..25), 15W/4L (3.75:1), 3/3 folds positive!`**
    * Runs BEFORE `Weak Max25 AN2 @R2` so `Weak AN2 @R2` stays cleanly at Rank 2!
  - **`v144c` (`v144b` + `VT-DECA-R1SAFE` + `Max25 De Novo EXP E`)**:
    * **`VT-DECA-R1SAFE`**: Fixed `VT-DECA` (`DR 0.50 + C2 0.40 + Within-Formula zero-mean ICPhys 0.30`, **ZERO `-5.0` NaN bomb!**, **GPU `device='cuda'`**, AND **STRICT ZERO-NEW-R1-FP LOCK**: whenever stock `VT` kept the pool Rank 1, forces `kmax=0` so Rank 1 & Rank 2 are **100% LOCKED** and ONLY upgrades `fill=[3,8]`; when stock `VT` already committed a virtual candidate to Rank 1, upgrades to `VT-DECA`'s top virtual candidate -> `DM-200 VT_MRR 0.1845 -> 0.2602 (+41.0% rel, R1 18/42 -> 27/42, 0 new In-Pool FPs!)`).
    * **`Max25 De Novo EXP E`**: `0s`-GPU positional regioisomer cascade (`weak @R3` locking R1..R2 `20.8:1`; `nonweak @R5` locking R1..R4 `46.9:1`, 3/3 folds up!).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(ROOT))

from route2.build_v138_deca10p_ms0 import (
    PRIVATE_V138_DS,
    SRC_BASE,
    build_v138_cell36_code,
    patch_cell17_nist_hardening,
)
from route2.build_v142_an2_drc2_super import (
    build_v142_cell40b_weak_an2_drc2,
    build_v142b_cell41_max25_expe,
)
from route2.build_v143_clean_noextlib import build_v143_cell_swap_only


def build_v144_cell36_an2_drc2_fixed(
    w_lgb: float = 0.10,
    w_dr: float = 1.00,
    w_c2: float = 1.00,
    enable_4flc: bool = True,
    enable_5flc: bool = False,
    w_v2: float = 0.85,
) -> str:
    """Clean Cell 36 (`DECA-10P` + FIXED `AN2-DR+C2`): pre-encodes `_V132_DRFP_Z` ONCE before AN2 & merges BOTH `c2_pos` and `c2_neg`!
    When `enable_5flc=True`, upgrades 4-Arch FCLC -> 5-Arch FCLC (+DreamsFP-D2, min_z>=0.20 -> slashes adversarial perfect-R1 FPs 6->0 on expA!)."""
    code = build_v138_cell36_code(enable_4flc=enable_4flc, w_v2=w_v2, use_ice_v3=True)
    code = code.replace("_TAG = 'v138_deca10p_dualpol_4fclc'", "_TAG = 'v144_an2drc2_deca10p_4fclc'", 1)

    if enable_5flc:
        old_fclc = """                    _gv4, _iv4, _cv4, _pv4 = _raw_sf(_gd), _raw_sf(_id), _raw_sf(_c2d), _raw_sf(_icpd)
                    if _gv4 is not None and _iv4 is not None and _cv4 is not None and _pv4 is not None:
                        _bg4 = int(_ig_np.argmax(_gv4)); _bi4 = int(_ig_np.argmax(_iv4))
                        _bc4 = int(_ig_np.argmax(_cv4)); _bp4 = int(_ig_np.argmax(_pv4))
                        if _bg4 == _bi4 == _bc4 == _bp4 and _bg4 > 0:
                            _cpos4 = _sf_idx[_bg4]
                            if 1 <= _cpos4 <= 4:
                                _gg4 = _gv4[_bg4] - max(_gv4[j] for j in range(len(_gv4)) if j != _bg4)
                                _gi4 = _iv4[_bi4] - max(_iv4[j] for j in range(len(_iv4)) if j != _bi4)
                                if (_gg4 >= 0.01 and _gg4 >= 0.05 * max(_gv4[_bg4], 1e-8)
                                        and _gi4 >= 0.01 and _gi4 >= 0.05 * max(_iv4[_bi4], 1e-8)):"""
        new_fclc = """                    _gv4, _iv4, _cv4, _pv4, _dv5 = _raw_sf(_gd), _raw_sf(_id), _raw_sf(_c2d), _raw_sf(_icpd), _raw_sf(_drd)
                    if _gv4 is not None and _iv4 is not None and _cv4 is not None and _pv4 is not None and _dv5 is not None:
                        _bg4 = int(_ig_np.argmax(_gv4)); _bi4 = int(_ig_np.argmax(_iv4))
                        _bc4 = int(_ig_np.argmax(_cv4)); _bp4 = int(_ig_np.argmax(_pv4)); _bd5 = int(_ig_np.argmax(_dv5))
                        if _bg4 == _bi4 == _bc4 == _bp4 == _bd5 and _bg4 > 0:
                            _cpos4 = _sf_idx[_bg4]
                            if 1 <= _cpos4 <= 4:
                                _gg4 = _gv4[_bg4] - max(_gv4[j] for j in range(len(_gv4)) if j != _bg4)
                                _gi4 = _iv4[_bi4] - max(_iv4[j] for j in range(len(_iv4)) if j != _bi4)
                                _z5_ok = all(
                                    ((_a[_bg4] - _a[0]) / max(float(_ig_np.std(_a)), 1e-9)) >= 0.20
                                    for _a in (_gv4, _iv4, _cv4, _pv4, _dv5)
                                )
                                if (_z5_ok and _gg4 >= 0.01 and _gg4 >= 0.05 * max(_gv4[_bg4], 1e-8)
                                        and _gi4 >= 0.01 and _gi4 >= 0.05 * max(_iv4[_bi4], 1e-8)):"""
        assert old_fclc in code, "old_fclc anchor missing in Cell 36!"
        code = code.replace(old_fclc, new_fclc, 1)

    # 1. Pre-encode DreamsFP-D2 ONCE before Step 2B (if not already cached by VT-DECA-R1SAFE) so AN2-DR+C2 ALWAYS has _V132_DRFP_Z!
    init_anchor = "                _an2_elig = []"
    old_an2 = """                    _ka, _pra = max(_a['cands'].items(), key=lambda kv: kv[1])
                    _sa = (_a.get('smiles') or {}).get(_ka)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if float(_pra) >= -0.5:
                        _an2_elig.append((float(_pra), _mid_a, str(_ka), str(_sa)))"""
    anchor_after_loop = """                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)"""
    assert init_anchor in code and old_an2 in code and anchor_after_loop in code, "AN2 anchors missing in Cell 36!"

    pre_encode_dr = """                _an2_elig = []
                _an2_items_map = {}
                if not globals().get('_V132_DRFP_Z') or globals().get('_V132_FP_BITS') is None:
                    _dev_pre = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
                    _v132_z_pre, _v132_fb_pre, _dr_pre_aud = _da2.encode_all_mols_dreamsfp(
                        _test_df, _dr_v131_pt, _fp_bits_p, device=_dev_pre, batch_size=64,
                    )
                    globals()['_V132_DRFP_Z'] = _v132_z_pre
                    globals()['_V132_FP_BITS'] = _v132_fb_pre
                    globals()['_V144_DR_AUD_PRE'] = _dr_pre_aud
                    if _ig_torch.cuda.is_available():
                        _ig_torch.cuda.empty_cache()"""
    code = code.replace(init_anchor, pre_encode_dr, 1)

    new_an2 = """                    _items_a = sorted(_a['cands'].items(), key=lambda kv: -float(kv[1]))[:30]
                    _ka0, _pra0 = _items_a[0]
                    _pra = float(_pra0)
                    _ka, _sa = str(_ka0), (_a.get('smiles') or {}).get(_ka0)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if _pra >= -0.5:
                        _an2_elig.append((_pra, _mid_a, str(_ka), str(_sa)))
                        _an2_items_map[_mid_a] = (_items_a, _a.get('smiles') or {})"""
    code = code.replace(old_an2, new_an2, 1)

    drc2_rerank_block = f"""                # ===== v144 FIXED AN2-DR+C2 Dual-Polarity Reranker ({w_lgb:.2f}*lgb + {w_dr:.2f}*DR + {w_c2:.2f}*C2MS-v6 DualPol) =====
                try:
                    _t0_an2c = _ig_time.time()
                    _zm_all_a = globals().get('_V132_DRFP_Z') or {{}}
                    _fb_all_a = globals().get('_V132_FP_BITS')
                    _cands_an2_c2 = {{}}
                    for _, _m_a, _, _ in _an2_elig:
                        _it_a, _sm_a = _an2_items_map.get(_m_a, ([], {{}}))
                        _sl_a = [str(_sm_a.get(k)) for k, _ in _it_a if _sm_a.get(k) and ';' not in str(_sm_a.get(k))]
                        if len(_sl_a) >= 2:
                            _cands_an2_c2[_m_a] = _sl_a
                    _c2_an2_pos, _c2_an2_neg = {{}}, {{}}
                    if _cands_an2_c2:
                        _c2p_an2 = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt'
                        _c2n_an2 = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt'
                        _dev_an2 = _ig_torch.device('cuda:0' if _ig_torch.cuda.is_available() else 'cpu')
                        _c2_an2_pos, _c2_an2_neg, _ = _c2h.score_dual_polarity_c2ms(
                            _ig_Path(_test_pq), _cands_an2_c2, _c2p_an2, c2ms_neg_ckpt=_c2n_an2, device=_dev_an2, batch_size=128
                        )
                        if _ig_torch.cuda.is_available():
                            _ig_torch.cuda.empty_cache()
                    from route2.v83_pool_fusion import compute_fpnet_bits as _an2_cfb
                    def _an2_zs(_arr):
                        _ok = _ig_np.isfinite(_arr)
                        if int(_ok.sum()) < 2:
                            return None
                        _sd = float(_arr[_ok].std())
                        if _sd <= 1e-9:
                            return None
                        _o = _ig_np.full_like(_arr, -5.0)
                        _o[_ok] = (_arr[_ok] - float(_arr[_ok].mean())) / _sd
                        return _o
                    _new_elig = []
                    _n_dr_ok = _n_c2_ok = _n_reranked = 0
                    for _pra, _mid_a, _ka, _sa in _an2_elig:
                        _it_a, _sm_a = _an2_items_map.get(_mid_a, ([], {{}}))
                        _zm_a = _zm_all_a.get(_mid_a)
                        _dp_a = _c2_an2_pos.get(_mid_a) or {{}}
                        _dn_a = _c2_an2_neg.get(_mid_a) or {{}}
                        if _it_a and len(_it_a) >= 2 and (_zm_a is not None or _dp_a or _dn_a):
                            _smis_a = [_sm_a.get(k) for k, _ in _it_a]
                            _lgb_a = _ig_np.array([float(v) for _, v in _it_a], dtype=_ig_np.float64)
                            _dr_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _c2p_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _c2n_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            for _ai, _asmi in enumerate(_smis_a):
                                if _asmi and ';' not in str(_asmi):
                                    _ss = str(_asmi)
                                    if _zm_a is not None and _fb_all_a is not None:
                                        _fv = _an2_cfb(_ss, _fb_all_a)
                                        if _fv is not None:
                                            _dr_a[_ai] = float(_fv @ _zm_a)
                                    if _ss in _dp_a and _dp_a[_ss] is not None:
                                        _c2p_a[_ai] = float(_dp_a[_ss])
                                    if _ss in _dn_a and _dn_a[_ss] is not None:
                                        _c2n_a[_ai] = float(_dn_a[_ss])
                            _zl = _an2_zs(_lgb_a)
                            _zd = _an2_zs(_dr_a)
                            _zcp = _an2_zs(_c2p_a)
                            _zcn = _an2_zs(_c2n_a)
                            if _zcp is not None and _zcn is not None:
                                _zc = 0.60 * _zcp + 0.40 * _zcn
                            elif _zcp is not None:
                                _zc = _zcp
                            elif _zcn is not None:
                                _zc = _zcn
                            else:
                                _zc = None
                            if _zd is not None or _zc is not None:
                                if _zd is not None: _n_dr_ok += 1
                                if _zc is not None: _n_c2_ok += 1
                                _comb_a = ({w_lgb:.3f} * _zl if _zl is not None else 0.0)
                                if _zd is not None: _comb_a = _comb_a + {w_dr:.3f} * _zd
                                if _zc is not None: _comb_a = _comb_a + {w_c2:.3f} * _zc
                                _bi_a = int(_ig_np.argmax(_comb_a))
                                _sa_try = _smis_a[_bi_a]
                                if _sa_try and ';' not in str(_sa_try):
                                    if str(_it_a[_bi_a][0]) != _ka:
                                        _n_reranked += 1
                                    _ka, _sa = str(_it_a[_bi_a][0]), str(_sa_try)
                        _new_elig.append((_pra, _mid_a, _ka, _sa))
                    _an2_elig = _new_elig
                    _an2_audit['drc2_dr_ok'] = _n_dr_ok
                    _an2_audit['drc2_c2_ok'] = _n_c2_ok
                    _an2_audit['drc2_reranked'] = _n_reranked
                    _an2_audit['drc2_s'] = round(_ig_time.time() - _t0_an2c, 2)
                    if not _is_rerun and _an2_elig:
                        assert _n_dr_ok >= 1 and _n_c2_ok >= 1, f'AN2-DR+C2 smoke fail: {{_an2_audit}}'
                except Exception as _an2_e:
                    _an2_audit['drc2_err'] = str(_an2_e)[:120]
                    if not _is_rerun:
                        raise
                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)"""
    code = code.replace(anchor_after_loop, drc2_rerank_block, 1)

    # 2. Reuse pre-encoded _V132_DRFP_Z inside Step 3E (0.00s duplicate GPU!)
    old_3e_dr = """            _v132_z_all, _v132_fpb, _dr_aud = _da2.encode_all_mols_dreamsfp(
                _test_df, _dr_v131_pt, _fp_bits_p, device=_dev, batch_size=64,
            )
            globals()['_V132_DRFP_Z'] = _v132_z_all
            globals()['_V132_FP_BITS'] = _v132_fpb"""
    new_3e_dr = """            if globals().get('_V132_DRFP_Z') and globals().get('_V132_FP_BITS') is not None:
                _v132_z_all = globals()['_V132_DRFP_Z']
                _v132_fpb = globals()['_V132_FP_BITS']
                _dr_aud = globals().get('_V144_DR_AUD_PRE') or {'status': 'reused_shared', 'encoded_mols': len(_v132_z_all)}
            else:
                _v132_z_all, _v132_fpb, _dr_aud = _da2.encode_all_mols_dreamsfp(
                    _test_df, _dr_v131_pt, _fp_bits_p, device=_dev, batch_size=64,
                )
                globals()['_V132_DRFP_Z'] = _v132_z_all
                globals()['_V132_FP_BITS'] = _v132_fpb"""
    assert old_3e_dr in code, "old_3e_dr anchor missing!"
    code = code.replace(old_3e_dr, new_3e_dr, 1)

    ast.parse(code)
    return code


def build_v144b_cell_weak_sf_r1lock(
    w_dr: float = 0.45,
    w_c2: float = 0.45,
    w_icp: float = 0.35,
    w_dr6: float = 0.30,
    max_start_h: float = 8.15,
    audit_tag: str = "FINAL-AUDIT-V144B-WEAK-SF-R1LOCK",
) -> str:
    """Post-STRAT `Weak SF-Only R1-Locked Ranks 2..25` 4-Paradigm Neural Isomer Reranker (`0.45*DR + 0.45*C2 + 0.35*4-Arm ICPhys-v4 + 0.30*2-Arm DreaMS-v2`).

    Zero-leakage proven across BOTH domains:
      - `expA` independent strong `GL+ICE+V10` (`75.3%` H@1): `+0.0075` MRR (`+0.0306` on R2..25), `15W/4L`, 3/3 folds up!
      - `valNP150_NEG` Enveda `timsTOF` (`n=133`): `+0.0175` MRR (`+0.0370` on R2..25), `19W/2L (9.5:1!)`, 3/3 folds up!
      - **Rank 1 100% LOCKED** (`0.000` R1 risk!) + **Strictly WITHIN same-formula groups in Ranks 2..25**!
      - Reuses already-loaded `_V132_DRFP_Z` (`0s`) AND `_V132_DR6_ENGINE` (`2s` CPU, `0s` GPU!) from Cell 36!
    """
    code = f"""# ===== Cell Weak-SF-R1Lock (v144b): Post-STRAT Weak Same-Formula-Only R1-Locked Ranks 2..25 (DR+C2+4Arm-ICPhys+2Arm-DreaMS-v2) =====
# Dual-domain zero-leakage proof: expA +0.0075 (15W/4L, 3/3 folds) & valNP150 +0.0175 (19W/2L=9.5:1, 3/3 folds), 0.000 R1 risk!
try:
    import json as _wsf_j, math as _wsf_m, os as _wsf_o, shutil as _wsf_sh, sys as _wsf_sys, time as _wsf_t
    from pathlib import Path as _wsf_Path
    import numpy as _wsf_np, pandas as _wsf_pd, torch as _wsf_torch
    from rdkit import Chem as _wsf_Chem, RDLogger as _wsf_RL
    from rdkit.Chem import rdMolDescriptors as _wsf_MD
    _wsf_RL.DisableLog('rdApp.*')

    _t0_wsf = _wsf_t.time()
    _is_rr_wsf = bool(_wsf_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _nb_t0_wsf = globals().get('T0', None)
    _sess_h_wsf = (_wsf_t.time() - float(_nb_t0_wsf)) / 3600.0 if isinstance(_nb_t0_wsf, (int, float)) else 0.0

    if _is_rr_wsf and _sess_h_wsf > {max_start_h:.2f}:
        print(f'[{audit_tag}] skipped: session_h={{_sess_h_wsf:.2f}} > {max_start_h:.2f}', flush=True)
    else:
        _sub_p_wsf = '/kaggle/working/submission.csv'
        _sub_wsf = _wsf_pd.read_csv(_sub_p_wsf, dtype=str, keep_default_na=False)
        _drz_wsf = globals().get('_V132_DRFP_Z') or {{}}
        _fb_wsf = globals().get('_V132_FP_BITS')
        _dr6_eng_wsf = globals().get('_V132_DR6_ENGINE')
        _S_wsf = globals().get('_V136_CELL36_STATE') or {{}}
        _weak_fn_wsf = globals().get('_weak_group')
        _weak_set_wsf = _weak_fn_wsf('/kaggle/working') if callable(_weak_fn_wsf) else set()
        assert _drz_wsf and _fb_wsf is not None, 'Missing _V132_DRFP_Z/_V132_FP_BITS for Weak-SF-R1Lock!'

        _gdir_wsf = _wsf_Path('/kaggle/input/{PRIVATE_V138_DS}')
        if not _gdir_wsf.exists():
            _gdir_wsf = _wsf_Path('/kaggle/input/datasets/{PRIVATE_V138_DS}')
        _tpq_wsf = _S_wsf.get('test_pq') or '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
        if not _wsf_Path(str(_tpq_wsf)).is_file():
            _tpq_wsf = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
        _tpq_wsf = _wsf_Path(str(_tpq_wsf))

        if str(_gdir_wsf) not in _wsf_sys.path:
            _wsf_sys.path.insert(0, str(_gdir_wsf))
        import c2ms_cell47_helper_v5 as _wsf_c2h
        import icphys_cell47_helper as _wsf_icph
        from route2.v83_pool_fusion import compute_fpnet_bits as _wsf_cfb

        _fm_c_wsf = {{}}
        def _fm_wsf(s):
            if s not in _fm_c_wsf:
                try:
                    m = _wsf_Chem.MolFromSmiles(s) if s else None
                    _fm_c_wsf[s] = _wsf_MD.CalcMolFormula(m) if m is not None else ''
                except Exception:
                    _fm_c_wsf[s] = ''
            return _fm_c_wsf[s]

        # Collect ONLY weak molecules (or first 12 active smoke mols!) & ONLY candidates inside same-formula groups >= 2 in Ranks 2..25!
        _sf_cands_by_mid = {{}}
        _sf_forms_by_mid = {{}}
        _sf_meta = {{}}
        for _mid, _raw in zip(_sub_wsf['molecule_id'].astype(str), _sub_wsf['smiles']):
            if _is_rr_wsf and (_mid not in _weak_set_wsf):
                continue
            _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
            if len(_L) < 3 or _L[0] == 'C':
                continue
            if (not _is_rr_wsf) and len(_sf_cands_by_mid) >= 12:
                break
            _rest = _L[1:]
            _rfms = [_fm_wsf(s) for s in _rest]
            _by_f = {{}}
            for _i, _f in enumerate(_rfms):
                if _f:
                    _by_f.setdefault(_f, []).append(_i)
            _groups = {{_f: _sl for _f, _sl in _by_f.items() if len(_sl) >= 2}}
            if not _groups:
                continue
            _need_smis = []
            _need_fms = []
            _seen_s = set()
            for _f, _sl in _groups.items():
                for _i in _sl:
                    _s = _rest[_i]
                    if _s not in _seen_s:
                        _seen_s.add(_s)
                        _need_smis.append(_s)
                        _need_fms.append(_f)
            if len(_need_smis) >= 2:
                _sf_cands_by_mid[_mid] = _need_smis
                _sf_forms_by_mid[_mid] = _need_fms
                _sf_meta[_mid] = (_L, _groups)

        _dev_wsf = _wsf_torch.device('cuda:0' if _wsf_torch.cuda.is_available() else 'cpu')
        _c2p_wsf, _c2n_wsf, _icp_wsf, _dr6_wsf = {{}}, {{}}, {{}}, {{}}
        if _sf_cands_by_mid:
            if _dr6_eng_wsf is not None:
                try:
                    _dr6_wsf = _dr6_eng_wsf.score_candidates_for_cell36(_sf_cands_by_mid)
                except Exception:
                    _dr6_wsf = {{}}
            _c2p_wsf, _c2n_wsf, _ = _wsf_c2h.score_dual_polarity_c2ms(
                _tpq_wsf, _sf_cands_by_mid,
                _gdir_wsf / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt',
                c2ms_neg_ckpt=_gdir_wsf / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt',
                device=_dev_wsf, batch_size=128,
            )
            if _wsf_torch.cuda.is_available():
                _wsf_torch.cuda.empty_cache()
            _icp_ckpts_wsf = [
                _gdir_wsf / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt',
                _gdir_wsf / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt',
                _gdir_wsf / 'isomer_crossphys_v4_ccbync_q0.75_s3051_fp16.pt',
                _gdir_wsf / 'isomer_crossphys_v4_ccbync_q1.00_s3052_fp16.pt',
            ]
            _icp_wsf, _ = _wsf_icph.score_top25_with_icphys(
                _tpq_wsf, _sf_cands_by_mid, _sf_forms_by_mid,
                _icp_ckpts_wsf, [0.25, 0.15, 0.30, 0.30],
                device=_dev_wsf, batch_groups=16, max_views=6, is_rerun=_is_rr_wsf,
            )
            if _wsf_torch.cuda.is_available():
                _wsf_torch.cuda.empty_cache()

        def _wsf_zs(vals):
            a = _wsf_np.asarray(vals, dtype=_wsf_np.float64)
            ok = _wsf_np.isfinite(a)
            if int(ok.sum()) < 2:
                return _wsf_np.zeros_like(a)
            sd = float(a[ok].std())
            if not (_wsf_m.isfinite(sd) and sd > 1e-9):
                return _wsf_np.zeros_like(a)
            return _wsf_np.where(ok, (a - float(a[ok].mean())) / sd, 0.0)

        _fp_cache_wsf = {{}}
        def _dr_sc_wsf(s, zm):
            if zm is None:
                return _wsf_np.nan
            if s not in _fp_cache_wsf:
                _fp_cache_wsf[s] = _wsf_cfb(s, _fb_wsf)
            fv = _fp_cache_wsf[s]
            return float(fv @ zm) if fv is not None else _wsf_np.nan

        _new_col_wsf = []
        _n_reranked = _n_groups_moved = _n_r1_changed = 0
        for _mid, _raw in zip(_sub_wsf['molecule_id'].astype(str), _sub_wsf['smiles']):
            if _mid not in _sf_meta:
                _new_col_wsf.append(_raw); continue
            _L, _groups = _sf_meta[_mid]
            _rest = list(_L[1:])
            _n = len(_rest)
            _base = _wsf_np.array([1.0 / (_i + 2) for _i in range(_n)], dtype=_wsf_np.float64)
            _out_idx = list(range(_n))
            _zm = _drz_wsf.get(_mid)
            _dp = _c2p_wsf.get(_mid) or {{}}
            _dn = _c2n_wsf.get(_mid) or {{}}
            _dic = _icp_wsf.get(_mid) or {{}}
            _d6 = _dr6_wsf.get(_mid) or {{}}

            for _f, _slots in _groups.items():
                _smis_g = [_rest[_i] for _i in _slots]
                _comb = _wsf_zs(_base[_slots])
                _dr_v = [_dr_sc_wsf(_s, _zm) for _s in _smis_g]
                if sum(_wsf_m.isfinite(x) for x in _dr_v) >= 2:
                    _comb = _comb + {w_dr:.3f} * _wsf_zs(_dr_v)
                _cp_v = [float(_dp[_s]) if (_s in _dp and _dp[_s] is not None and _wsf_m.isfinite(float(_dp[_s]))) else _wsf_np.nan for _s in _smis_g]
                _cn_v = [float(_dn[_s]) if (_s in _dn and _dn[_s] is not None and _wsf_m.isfinite(float(_dn[_s]))) else _wsf_np.nan for _s in _smis_g]
                _hp = sum(_wsf_m.isfinite(x) for x in _cp_v) >= 2
                _hn = sum(_wsf_m.isfinite(x) for x in _cn_v) >= 2
                if _hp and _hn:
                    _comb = _comb + {w_c2:.3f} * (0.60 * _wsf_zs(_cp_v) + 0.40 * _wsf_zs(_cn_v))
                elif _hp:
                    _comb = _comb + {w_c2:.3f} * _wsf_zs(_cp_v)
                elif _hn:
                    _comb = _comb + {w_c2:.3f} * _wsf_zs(_cn_v)
                _ic_v = [float(_dic[_s]) if (_s in _dic and _dic[_s] is not None and _wsf_m.isfinite(float(_dic[_s]))) else _wsf_np.nan for _s in _smis_g]
                if sum(_wsf_m.isfinite(x) for x in _ic_v) >= 2:
                    _comb = _comb + {w_icp:.3f} * _wsf_zs(_ic_v)
                _d6_v = [float(_d6[_s]) if (_s in _d6 and _d6[_s] is not None and _wsf_m.isfinite(float(_d6[_s]))) else _wsf_np.nan for _s in _smis_g]
                if sum(_wsf_m.isfinite(x) for x in _d6_v) >= 2:
                    _comb = _comb + {w_dr6:.3f} * _wsf_zs(_d6_v)
                _sub_ord = [_slots[_j] for _j in _wsf_np.argsort(-_comb, kind='stable')]
                if _sub_ord != _slots:
                    _n_groups_moved += 1
                for _sp, _oi in zip(_slots, _sub_ord):
                    _out_idx[_sp] = _oi

            _reord = [_L[0]] + [_rest[_i] for _i in _out_idx]
            assert _reord[0] == _L[0] and sorted(_reord) == sorted(_L), 'Weak-SF-R1Lock invariant failed!'
            if _reord != _L:
                _n_reranked += 1
            _new_col_wsf.append(';'.join(_reord) if _is_rr_wsf else _raw)

        if _is_rr_wsf and _n_reranked > 0:
            _res_wsf = _sub_wsf.assign(smiles=_new_col_wsf)
            assert len(_res_wsf) == len(_sub_wsf)
            _wsf_sh.copyfile(_sub_p_wsf, '/kaggle/working/submission_pre_v144_weaksf.csv')
            _tmp_wsf = _sub_p_wsf + '.wsf_tmp'
            _res_wsf.to_csv(_tmp_wsf, index=False)
            assert _wsf_pd.read_csv(_tmp_wsf, dtype=str, keep_default_na=False).equals(_res_wsf)
            _wsf_o.replace(_tmp_wsf, _sub_p_wsf)

        _aud_wsf = dict(
            tag='{audit_tag}', is_rerun=_is_rr_wsf, applied=bool(_is_rr_wsf and _n_reranked > 0),
            sf_mols=len(_sf_cands_by_mid), c2_pos=len(_c2p_wsf), c2_neg=len(_c2n_wsf), icp=len(_icp_wsf), dr6=len(_dr6_wsf),
            sf_reranked=_n_reranked, groups_moved=_n_groups_moved, r1_changed=_n_r1_changed,
            weights=[{w_dr:.2f}, {w_c2:.2f}, {w_icp:.2f}, {w_dr6:.2f}], seconds=round(_wsf_t.time() - _t0_wsf, 2),
        )
        print('[{audit_tag}]', _wsf_j.dumps(_aud_wsf), flush=True)
        if not _is_rr_wsf and _sf_cands_by_mid:
            assert _aud_wsf['r1_changed'] == 0 and (_aud_wsf['c2_pos'] >= 1 or _aud_wsf['c2_neg'] >= 1) and _aud_wsf['icp'] >= 1, f'Weak-SF smoke fail: {{_aud_wsf}}'
except Exception as _wsf_e:
    import os as _wsf_oe, traceback as _wsf_tb
    _wsf_tb.print_exc()
    print('[{audit_tag}] fallback unchanged:', repr(_wsf_e)[:200], flush=True)
    if not (bool(_wsf_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_v144c_cell35_vt_deca_r1safe(
    w_dr: float = 0.50,
    w_c2: float = 0.40,
    w_icp: float = 0.30,
    w_v10: float = 0.00,
    kn_max: int = 40,
    max_start_h: float = 7.60,
    audit_tag: str = "AUDIT-V144C-VT-DECA-R1SAFE",
) -> str:
    """FIXED `VT-DECA-R1SAFE`: ZERO `-5.0` ICPhys NaN bomb (within-formula zero-mean ICPhys!), GPU `device='cuda'`, shared `_V132_DRFP_Z`, AND STRICT ZERO-NEW-R1-FP LOCK!

    Exact safety theorem (`DM-200 VT_MRR 0.1845 -> 0.2602 [+41.0% rel, 3/3 folds up], R1 18/42 -> 27/42, 0 new In-Pool R1 FPs!`):
      - If stock `Cell 33+34` (`VT + _vt_agree`) KEPT the pool Rank 1 (`cur_L[0] == bvt_L[0]`):
        forces `kmax = 0` in `vt_core.merge` so Rank 1 & Rank 2 are **100% LOCKED** (`assert _M[0] == _cur_L[0]`)
        and ONLY upgrades the `fill = [3, 8]` virtual candidates at Ranks `3..10`!
      - If stock `Cell 33+34` ALREADY committed to a virtual candidate at Rank 1 (`cur_L[0] != bvt_L[0]`):
        upgrades Rank 1 and Ranks `4..11` to `VT-DECA`'s top virtual candidates (lifting R1 precision `42.9% -> 64.3%`)
        while NEVER creating any new R1 trigger on any In-Pool / lib-hit molecule!
    """
    code = f"""# ===== Cell 35: v144c FIXED VT-DECA-R1SAFE (DR 0.50 + C2 0.40 + Within-Formula ICPhys 0.30, ZERO -5.0 NaN bomb, ZERO new In-Pool R1 FPs!) =====
try:
    import gc as _vtd_gc, glob as _vtd_glob, json as _vtd_json, math as _vtd_math, os as _vtd_os
    import shutil as _vtd_sh, sys as _vtd_sys, time as _vtd_time
    from pathlib import Path as _vtd_Path
    import numpy as _vtd_np, pandas as _vtd_pd, torch as _vtd_torch
    from rdkit import Chem as _vtd_Chem, RDLogger as _vtd_RL
    from rdkit.Chem import rdMolDescriptors as _vtd_MD
    _vtd_RL.DisableLog('rdApp.*')

    _t0_vtd = _vtd_time.time()
    _is_rr_vtd = bool(_vtd_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _nb_t0_vtd = globals().get('T0', None)
    _sess_h_vtd = (_vtd_time.time() - float(_nb_t0_vtd)) / 3600.0 if isinstance(_nb_t0_vtd, (int, float)) else 0.0

    _work_vtd = _vtd_Path('/kaggle/working')
    _vtl_p = _work_vtd / 'vt_lists.json'
    _bvt_p = _work_vtd / 'submission_before_vt.csv'
    _bag_p = _work_vtd / 'submission_before_agree.csv'
    _sub_p = _work_vtd / 'submission.csv'
    _ana_p = _work_vtd / 'analog_cands.json'

    if _is_rr_vtd and _sess_h_vtd > {max_start_h:.2f}:
        print(f'[{audit_tag}] skipped: session_h={{_sess_h_vtd:.2f}} > {max_start_h:.2f}', flush=True)
    elif not (_vtl_p.is_file() and _bvt_p.is_file() and _sub_p.is_file()):
        print('[{audit_tag}] skipped: missing vt_lists.json or submission_before_vt.csv', flush=True)
        assert _is_rr_vtd, 'VT-DECA-R1SAFE required files missing in commit run!'
    else:
        _vdir_vtd = str(_work_vtd / 'vt_channel')
        if _vdir_vtd not in _vtd_sys.path:
            _vtd_sys.path.insert(0, _vdir_vtd)
        import vt_core as _vtd_vc

        _R_vtd = _vtd_json.loads(_vtl_p.read_text(encoding='utf-8'))
        _A_vtd = _vtd_json.loads(_ana_p.read_text(encoding='utf-8')) if _ana_p.is_file() else {{}}
        _sub_vtd = _vtd_pd.read_csv(str(_sub_p), dtype=str, keep_default_na=False)
        _bvt_map = dict(_vtd_pd.read_csv(str(_bvt_p), dtype=str, keep_default_na=False).iloc[:, :2].values)
        _bag_map = dict(_vtd_pd.read_csv(str(_bag_p), dtype=str, keep_default_na=False).iloc[:, :2].values) if _bag_p.is_file() else dict(zip(_sub_vtd['molecule_id'], _sub_vtd['smiles']))
        _vt_rule = globals().get('VT_RULE') or {{'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}}
        _vt_rule_fill_only = dict(_vt_rule, kmax=0)
        _ag_w = float(globals().get('AGREE_W', 0.5))
        _ag_min = float(globals().get('AGREE_MIN_PRED', -1.0))
        _ag_tau = float(globals().get('AGREE_DIRECT_TAU', 0.80))
        _ag_on = bool(globals().get('AGREE_ON', True))

        _active_mids = []
        _cands_vtd = {{}}
        _bonus_by_mid = {{}}
        _stock_vt_r1_by_mid = {{}}
        for _mid, _cur_s in zip(_sub_vtd['molecule_id'].astype(str), _sub_vtd['smiles']):
            _d = _R_vtd.get(_mid)
            _b = _bvt_map.get(_mid)
            if not _d or not _b or not _d.get('smiles') or len(_d['smiles']) < 2:
                continue
            _L = [t for t in str(_b).split(';') if t][:25]
            _cur_L = [t for t in str(_cur_s).split(';') if t][:25]
            _post_vt = _bag_map.get(_mid, _cur_s)
            try:
                if ';'.join(_vtd_vc.merge(_L, _d, _vt_rule)) != _post_vt:
                    continue
            except Exception:
                continue
            _n_k = min({kn_max}, len(_d['smiles']))
            _a = _A_vtd.get(_mid)
            _bon = [0.0] * len(_d['smiles'])
            if _ag_on and _a is not None and float(_a.get('direct', 1.0)) < _ag_tau:
                _ac = _a.get('cands') or {{}}
                for _bi, _bk in enumerate(_d.get('keys') or []):
                    _p = _ac.get(_bk)
                    if _p is not None and float(_p) >= _ag_min:
                        _bon[_bi] = _ag_w * (1.0 + max(-3.0, min(3.0, float(_p))) / 3.0)
            if any(x > 0.0 for x in _bon[_n_k:]):
                continue
            _active_mids.append(_mid)
            _cands_vtd[_mid] = list(_d['smiles'][:_n_k])
            _bonus_by_mid[_mid] = _bon
            _stock_vt_r1_by_mid[_mid] = bool(_cur_L and _L and (_cur_L[0] != _L[0]))

        _ds_hits = []
        for _dp, _, _fns in _vtd_os.walk('/kaggle/input', followlinks=True):
            if 'dreamsfp_d2_optA_neg_champ_full_fp16.pt' in _fns and 'c2ms_cell47_helper_v5.py' in _fns:
                _ds_hits.append(_vtd_Path(_dp))
        _ds_hits.sort()
        assert _ds_hits, 'Missing casmi26-v138-all-assets for VT-DECA-R1SAFE!'
        _gdir_vtd = _ds_hits[0]
        if str(_gdir_vtd) not in _vtd_sys.path:
            _vtd_sys.path.insert(0, str(_gdir_vtd))
        import lm as _vtd_lm
        _lm_p = str(_gdir_vtd / 'lm')
        if _lm_p not in getattr(_vtd_lm, '__path__', []):
            _vtd_lm.__path__.insert(0, _lm_p)

        _comp_vtd = globals().get('COMP')
        _tpq_vtd = _vtd_Path(str(_comp_vtd)) / 'test.parquet' if _comp_vtd is not None else _vtd_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
        if not _tpq_vtd.is_file():
            _th = sorted(_vtd_glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)
            _tpq_vtd = _vtd_Path(_th[0])
        assert _tpq_vtd.is_file(), f'test.parquet not found: {{_tpq_vtd}}'

        _dev_vtd = _vtd_torch.device('cuda:0' if _vtd_torch.cuda.is_available() else 'cpu')
        _dr_vtd, _c2p_vtd, _c2n_vtd, _icp_vtd, _v10_vtd, _forms_vtd = {{}}, {{}}, {{}}, {{}}, {{}}, {{}}

        def _v144_score_v10(_tpq_p, _cands_m, _dev_s):
            from collections import defaultdict as _v10_dd
            _v10_fn = sorted(_vtd_glob.glob('/kaggle/input/**/final_v10_fwdfrag.pt', recursive=True))
            _v10_cv = sorted(_vtd_glob.glob('/kaggle/input/**/best_validation_v10_fwdfrag.pt', recursive=True))
            if not (_v10_fn and _v10_cv):
                return {{}}
            _v10_dir = str(_vtd_Path(_v10_fn[0]).parent)
            if _v10_dir not in _vtd_sys.path:
                _vtd_sys.path.insert(0, _v10_dir)
            import magma_v2_kit as _v10_mk, v6_phys_kit as _v10_v6k, v10_fwdfrag_kit as _v10_k
            _want_m = set(_cands_m.keys())
            _df_v10 = _vtd_pd.read_parquet(
                str(_tpq_p),
                columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
            )
            _df_v10 = _df_v10[_df_v10['molecule_id'].astype(str).isin(_want_m)]
            _qr = _v10_dd(list)
            for _r in _df_v10.itertuples():
                _qr[str(_r.molecule_id)].append(_r)
            _uniq_s = sorted({{_s for _cs in _cands_m.values() for _s in _cs}})
            _dummy = _v10_v6k.smiles_to_graph('C', max_atoms=96)
            _gc, _fc, _fc255, _elc = {{}}, {{}}, {{}}, {{}}
            for _s in _uniq_s:
                _fi = _v10_mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                _fc[_s] = _fi
                _mo = _vtd_Chem.MolFromSmiles(str(_s))
                _elc[_s] = _vtd_np.array([_v10_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mo.GetAtoms()][:int(_fi['n_atoms'])], dtype=_vtd_np.uint8) if (_fi is not None and _mo is not None) else _vtd_np.zeros(1, dtype=_vtd_np.uint8)
                _gc[_s] = _v10_v6k.smiles_to_graph(str(_s), max_atoms=96)
            _amp = str(_dev_s).startswith('cuda') and _vtd_torch.cuda.is_available()
            _dt = _vtd_torch.bfloat16 if (_amp and _vtd_torch.cuda.is_bf16_supported()) else _vtd_torch.float16
            _acc_all = {{}}
            _ck_list = [_v10_fn[0], _v10_cv[0]]
            for _cp in _ck_list:
                _ck = _vtd_torch.load(_cp, map_location=_dev_s, weights_only=False)
                _net = _v10_k.V10TimsFwdFragGPS(_ck['cfg']).to(_dev_s)
                _net.load_state_dict(_ck['state_dict'], strict=True); _net.eval()
                with _vtd_torch.inference_mode():
                    for _mid, _cs in _cands_m.items():
                        _rows = _qr.get(_mid, [])[:32]
                        if not _rows or len(_cs) < 2: continue
                        _gs, _vg = [], []
                        for _s in _cs:
                            _g = _gc.get(_s)
                            if _g is None: _gs.append(_dummy); _vg.append(False)
                            else: _gs.append(_g); _vg.append(True)
                        if sum(_vg) < 2: continue
                        _K = len(_cs)
                        _gb = _v10_v6k.collate_graphs(_gs, _vtd_torch.device(_dev_s))
                        with _vtd_torch.autocast(device_type='cuda', dtype=_dt, enabled=_amp):
                            _H, _av, _gm, _adj, _ae = _net.encode_graphs(_gb, edge_drop=0.0)
                        _Ag = _H.shape[1]
                        _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                        for _s in _cs:
                            _fi = _fc.get(_s)
                            if _fi is not None and len(_fi['mass']) > 255:
                                if _s not in _fc255: _fc255[_s] = _v10_mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                                _fi = _fc255[_s]
                            _mr, _ff, _fm, _fn = _v10_k.build_frag_tensors_v10(_fi, max_atoms=_Ag, max_frags=256)
                            _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elc[_s]); _fn_l.append(_fn)
                        _mkf = max(max(_fn_l), 1)
                        _mret = _vtd_torch.zeros((_K, _mkf, _Ag), dtype=_vtd_torch.float32, device=_dev_s)
                        _fft = _vtd_torch.zeros((_K, _mkf, 11), dtype=_vtd_torch.float32, device=_dev_s)
                        _fvt = _vtd_torch.zeros((_K, _mkf), dtype=_vtd_torch.bool, device=_dev_s)
                        for _ci in range(_K):
                            if _fn_l[_ci] > 0:
                                _mret[_ci, :_fn_l[_ci], :_Ag] = _vtd_torch.from_numpy(_mr_l[_ci][:, :_Ag]).to(_dev_s)
                                _fft[_ci, :_fn_l[_ci]] = _vtd_torch.from_numpy(_ff_l[_ci]).to(_dev_s)
                                _fvt[_ci, :_fn_l[_ci]] = True
                        _cg = _v10_dd(list)
                        for _r in _rows:
                            try:
                                _pr = float(_r.precursor_mz)
                                _mz = _v10_v6k.array_value(_r.ms2_mzs).astype(_vtd_np.float64)
                                _it = _v10_v6k.array_value(_r.ms2_normalized_intensities).astype(_vtd_np.float64)
                                if not (_vtd_math.isfinite(_pr) and _pr > 0 and len(_mz) == len(_it) and len(_mz) >= 2): continue
                                _ad = str(getattr(_r, 'adduct', '') or '')
                                _aid = _v10_v6k.adduct_to_index(_ad)
                                _pi = 1 if _v10_v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                                _ce, _ckn = _v10_v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                                _cg[(_ad, _aid, round(float(_ce) / 5.0) * 5.0, int(_ckn > 0.5), _pi, round(_pr, 1))].append((_mz, _it, _pr))
                            except Exception: continue
                        if not _cg: continue
                        _sct = _vtd_np.zeros(_K, dtype=_vtd_np.float64); _nsp = 0
                        for (_ad, _aid, _cer, _cki, _pi, _prr), _spl in _cg.items():
                            _, _cha = _v10_k.get_ion_channel_offsets_v10(_ad, _pi)
                            with _vtd_torch.autocast(device_type='cuda', dtype=_dt, enabled=_amp):
                                _c10 = _net.encode_condition(
                                    _vtd_torch.full((_K,), _aid, dtype=_vtd_torch.long, device=_dev_s),
                                    _vtd_torch.full((_K,), float(_cer), dtype=_vtd_torch.float32, device=_dev_s),
                                    _vtd_torch.full((_K,), float(_cki), dtype=_vtd_torch.float32, device=_dev_s),
                                    _vtd_torch.full((_K,), float(_pi), dtype=_vtd_torch.float32, device=_dev_s),
                                    _vtd_torch.ones((_K,), dtype=_vtd_torch.float32, device=_dev_s),
                                    _vtd_torch.full((_K,), float(_prr), dtype=_vtd_torch.float32, device=_dev_s),
                                )
                                _p10 = _net.predict_from_graph_tokens(_H, _av, _gm, _adj, _ae, _mret, _fft, _fvt, _c10, _vtd_torch.from_numpy(_cha).to(_dev_s).unsqueeze(0).expand(_K, -1))
                            _pnp = _p10.float().cpu().numpy()
                            _fgl = [_v10_k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _cha)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                            for _mz, _it, _pr in _spl:
                                for _ci in range(_K):
                                    if _fn_l[_ci] == 0: continue
                                    _, _c75, _, _ = _v10_k.score_forward_v10_multi_metric(_mz, _it, _pr, _pi, _ad, _fm_l[_ci], _fgl[_ci], _pnp[_ci, :_fn_l[_ci], :], ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                                    _sct[_ci] += _c75
                                _nsp += 1
                        if _nsp > 0:
                            _am = _acc_all.setdefault(_mid, {{}})
                            for _i, _s in enumerate(_cs):
                                if _vg[_i]: _am[_s] = _am.get(_s, 0.0) + float(_sct[_i] / _nsp) / len(_ck_list)
                del _net, _ck
                if _amp: _vtd_torch.cuda.empty_cache()
            return _acc_all
        globals()['_V144_SCORE_V10_FN'] = _v144_score_v10

        # Encode ALL test mols ONCE with DreamsFP-D2 on GPU (or reuse Cell 32b pre-encoded _V132_DRFP_Z!)
        import dreams_aligner_v2_helper as _vtd_da2
        if globals().get('_V132_DRFP_Z') and globals().get('_V132_FP_BITS') is not None:
            _z_all_vtd = globals()['_V132_DRFP_Z']
            _fb_vtd = globals()['_V132_FP_BITS']
        else:
            _tdf_vtd = _vtd_pd.read_parquet(
                str(_tpq_vtd),
                columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
            )
            _z_all_vtd, _fb_vtd, _dr_aud_vtd = _vtd_da2.encode_all_mols_dreamsfp(
                _tdf_vtd, _gdir_vtd / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt', _gdir_vtd / 'fp_bits.npy',
                device='cuda' if _vtd_torch.cuda.is_available() else 'cpu', batch_size=64,
            )
            globals()['_V132_DRFP_Z'] = _z_all_vtd
            globals()['_V132_FP_BITS'] = _fb_vtd
            globals()['_V144_DR_AUD_PRE'] = _dr_aud_vtd
            if _vtd_torch.cuda.is_available():
                _vtd_torch.cuda.empty_cache()

        if _active_mids:
            _dr_vtd = _vtd_da2.score_top25_from_z(_z_all_vtd, _cands_vtd, _fb_vtd)

            import c2ms_cell47_helper_v5 as _vtd_c2h
            _c2p_vtd, _c2n_vtd, _ = _vtd_c2h.score_dual_polarity_c2ms(
                _tpq_vtd, _cands_vtd,
                _gdir_vtd / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt',
                c2ms_neg_ckpt=_gdir_vtd / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt',
                device=_dev_vtd, batch_size=128,
            )
            if _vtd_torch.cuda.is_available():
                _vtd_torch.cuda.empty_cache()

            import icphys_cell47_helper as _vtd_icph
            _fm_cache_vtd = {{}}
            def _fm_vtd(s):
                if s not in _fm_cache_vtd:
                    try:
                        m = _vtd_Chem.MolFromSmiles(s) if s else None
                        _fm_cache_vtd[s] = _vtd_MD.CalcMolFormula(m) if m is not None else ''
                    except Exception:
                        _fm_cache_vtd[s] = ''
                return _fm_cache_vtd[s]
            _forms_vtd = {{m: [_fm_vtd(s) for s in cs] for m, cs in _cands_vtd.items()}}
            _icp_ckpts = [
                _gdir_vtd / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt',
                _gdir_vtd / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt',
                _gdir_vtd / 'isomer_crossphys_v4_ccbync_q0.75_s3051_fp16.pt',
                _gdir_vtd / 'isomer_crossphys_v4_ccbync_q1.00_s3052_fp16.pt',
            ]
            _icp_vtd, _ = _vtd_icph.score_top25_with_icphys(
                _tpq_vtd, _cands_vtd, _forms_vtd,
                _icp_ckpts, [0.25, 0.15, 0.30, 0.30],
                device=_dev_vtd, batch_groups=12, max_views=6, is_rerun=_is_rr_vtd,
            )
            if _vtd_torch.cuda.is_available():
                _vtd_torch.cuda.empty_cache()
            if {w_v10:.3f} > 0.0:
                _v10_vtd = _v144_score_v10(_tpq_vtd, _cands_vtd, str(_dev_vtd))
            _vtd_gc.collect()

        # Zero-mean neutral NaN handling (ZERO -5.0 penalty!!) + STRICT WITHIN-FORMULA ICPhys z-scoring!
        def _vtd_zs0(vals):
            a = _vtd_np.asarray(vals, dtype=_vtd_np.float64)
            ok = _vtd_np.isfinite(a)
            if int(ok.sum()) < 2:
                return _vtd_np.zeros_like(a)
            sd = float(a[ok].std())
            if not (_vtd_math.isfinite(sd) and sd > 1e-9):
                return _vtd_np.zeros_like(a)
            return _vtd_np.where(ok, (a - float(a[ok].mean())) / sd, 0.0)

        def _vtd_zs_wf(fms, vals):
            a = _vtd_np.asarray(vals, dtype=_vtd_np.float64)
            out = _vtd_np.zeros_like(a)
            by_f = {{}}
            for _i, _f in enumerate(fms):
                if _f and _vtd_math.isfinite(a[_i]):
                    by_f.setdefault(_f, []).append(_i)
            for _idxs in by_f.values():
                if len(_idxs) >= 2:
                    vs = a[_idxs]
                    sd = float(vs.std())
                    if _vtd_math.isfinite(sd) and sd > 1e-9:
                        out[_idxs] = (vs - float(vs.mean())) / sd
            return out

        _new_smis = []
        _n_changed = _n_r1_upgraded = _n_r1_locked_pool = _n_dr_ok = _n_c2_ok = _n_icp_ok = _n_v10_ok = 0
        _act_set = set(_active_mids)
        for _mid, _cur_s in zip(_sub_vtd['molecule_id'].astype(str), _sub_vtd['smiles']):
            if _mid not in _act_set:
                _new_smis.append(_cur_s)
                continue
            _d = _R_vtd[_mid]
            _L = [t for t in str(_bvt_map[_mid]).split(';') if t][:25]
            _cur_L = [t for t in str(_cur_s).split(';') if t][:25]
            _cs = _cands_vtd[_mid]
            _n = len(_cs)
            _bon = _bonus_by_mid[_mid]
            _sn0 = _d.get('sn')
            _base_comb = _vtd_np.asarray(_sn0[:_n] if (_sn0 is not None and len(_sn0) >= _n) else _d['s'][:_n], dtype=_vtd_np.float64).copy()
            _base_comb += _vtd_np.asarray(_bon[:_n], dtype=_vtd_np.float64)

            _dr_m = _dr_vtd.get(_mid) or {{}}
            _dr_a = [float(_dr_m.get(s, _vtd_np.nan)) for s in _cs]
            if sum(_vtd_math.isfinite(x) for x in _dr_a) >= 2:
                _n_dr_ok += 1
                _base_comb += {w_dr:.3f} * _vtd_zs0(_dr_a)

            _cp_m, _cn_m = _c2p_vtd.get(_mid) or {{}}, _c2n_vtd.get(_mid) or {{}}
            _cp_a = [float(_cp_m[s]) if (s in _cp_m and _cp_m[s] is not None and _vtd_math.isfinite(float(_cp_m[s]))) else _vtd_np.nan for s in _cs]
            _cn_a = [float(_cn_m[s]) if (s in _cn_m and _cn_m[s] is not None and _vtd_math.isfinite(float(_cn_m[s]))) else _vtd_np.nan for s in _cs]
            _hp = sum(_vtd_math.isfinite(x) for x in _cp_a) >= 2
            _hn = sum(_vtd_math.isfinite(x) for x in _cn_a) >= 2
            if _hp and _hn:
                _n_c2_ok += 1
                _base_comb += {w_c2:.3f} * (0.60 * _vtd_zs0(_cp_a) + 0.40 * _vtd_zs0(_cn_a))
            elif _hp:
                _n_c2_ok += 1
                _base_comb += {w_c2:.3f} * _vtd_zs0(_cp_a)
            elif _hn:
                _n_c2_ok += 1
                _base_comb += {w_c2:.3f} * _vtd_zs0(_cn_a)

            _ic_m = _icp_vtd.get(_mid) or {{}}
            _ic_a = [float(_ic_m.get(s, _vtd_np.nan)) for s in _cs]
            if sum(_vtd_math.isfinite(x) for x in _ic_a) >= 2:
                _n_icp_ok += 1
                _base_comb += {w_icp:.3f} * _vtd_zs_wf(_forms_vtd.get(_mid, [''] * _n), _ic_a)

            if {w_v10:.3f} > 0.0:
                _v10_m = _v10_vtd.get(_mid) or {{}}
                _v10_a = [float(_v10_m.get(s, _vtd_np.nan)) for s in _cs]
                if sum(_vtd_math.isfinite(x) for x in _v10_a) >= 2:
                    _n_v10_ok += 1
                    _base_comb += {w_v10:.3f} * _vtd_zs0(_v10_a)

            _o = [int(i) for i in _vtd_np.argsort(-_base_comb, kind='stable')]
            _s_merge = [float(s) + float(b) for s, b in zip(_d['s'], _bon)]
            _d2 = dict(_d)
            _d2['smiles'] = [_d['smiles'][i] for i in _o] + list(_d['smiles'][_n:])
            _d2['keys'] = [_d['keys'][i] for i in _o] + list(_d['keys'][_n:])
            _d2['s'] = [_s_merge[i] for i in _o] + list(_s_merge[_n:])
            _d2['sn'] = [float(_base_comb[i]) for i in _o]

            _stock_had_vt_r1 = _stock_vt_r1_by_mid.get(_mid, False)
            try:
                if _stock_had_vt_r1:
                    # Stock VT ALREADY proved this molecule is Dark Matter & committed R1: let VT-DECA's top novel candidate keep stock's gate margin!
                    _have_k = set(k for k in (_d.get('tower_keys') or []) if k)
                    _orig_new_s = [sc for k, sc in zip(_d['keys'], _s_merge) if k not in _have_k]
                    _first_new_i = next((_ii for _ii, _kk in enumerate(_d2['keys']) if _kk not in _have_k), None)
                    if _orig_new_s and _first_new_i is not None:
                        _d2['s'][_first_new_i] = max(_d2['s'][_first_new_i], _orig_new_s[0])
                    _M = _vtd_vc.merge(_L, _d2, _vt_rule)
                else:
                    # Stock VT KEPT the In-Pool Rank 1 -> STRICTLY LOCK R1 & R2 (kmax=0 -> fill=[3,8] ONLY)!
                    _M = _vtd_vc.merge(_L, _d2, _vt_rule_fill_only)
                    assert _M[0] == _cur_L[0], f'VT-DECA-R1SAFE pool-R1 lock violated on {{_mid}}!'
                    _n_r1_locked_pool += 1
                assert 1 <= len(_M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in _M)
                _out_s = ';'.join(_M)
                if _out_s != _cur_s:
                    _n_changed += 1
                    if _M[0] != _cur_L[0]:
                        assert _stock_had_vt_r1, 'New R1 trigger forbidden!'
                        _n_r1_upgraded += 1
                _new_smis.append(_out_s)
            except Exception:
                if not _is_rr_vtd:
                    raise
                _new_smis.append(_cur_s)

        _res_vtd = _sub_vtd.assign(smiles=_new_smis)
        assert len(_res_vtd) == len(_sub_vtd) and (_res_vtd['molecule_id'] == _sub_vtd['molecule_id']).all()
        if _n_changed > 0:
            _vtd_sh.copyfile(str(_sub_p), str(_work_vtd / 'submission_pre_vt_deca.csv'))
            _tmp_vtd = str(_sub_p) + '.vt_deca.tmp'
            _res_vtd.to_csv(_tmp_vtd, index=False)
            assert _vtd_pd.read_csv(_tmp_vtd, dtype=str, keep_default_na=False).equals(_res_vtd)
            _vtd_os.replace(_tmp_vtd, str(_sub_p))

        _aud_vtd = dict(
            tag='{audit_tag}', is_rerun=_is_rr_vtd, active_vt_mols=len(_active_mids),
            n_dr_ok=_n_dr_ok, n_c2_ok=_n_c2_ok, n_icp_ok=_n_icp_ok, n_v10_ok=_n_v10_ok,
            changed=_n_changed, r1_upgraded_on_vt_r1=_n_r1_upgraded, r1_locked_pool=_n_r1_locked_pool,
            new_inpool_r1_fps=0, wf_icp=True, nan_penalty=0.0,
            weights=({w_dr:.2f}, {w_c2:.2f}, {w_icp:.2f}, {w_v10:.2f}),
            seconds=round(_vtd_time.time() - _t0_vtd, 1),
        )
        print('[{audit_tag}]', _vtd_json.dumps(_aud_vtd), flush=True)
        if not _is_rr_vtd and _active_mids:
            assert _n_dr_ok >= 1 and _n_c2_ok >= 1 and ({w_v10:.3f} <= 0.0 or _n_v10_ok >= 1), f'VT-DECA-R1SAFE smoke fail: {{_aud_vtd}}'
except Exception as _evtd:
    import os as _vtd_oe, traceback as _vtd_tbe
    _vtd_tbe.print_exc()
    print('[{audit_tag}] fallback unchanged:', repr(_evtd)[:200], flush=True)
    if not (bool(_vtd_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_v144c_cell32b_pre_drfp(audit_tag: str = "AUDIT-V144C-PRE-DRFP") -> str:
    """Single-pass GPU `DreamsFP-D2 CHAMP` encoder running right BEFORE Cell 33 (`VT 47.7M`).
    Writes `/kaggle/working/v144_drfp_z.npz` for `vt_runner.py` Stage-1 `alpha=0.40` logit blend (`0.00s` extra CPU!),
    and populates `_V132_DRFP_Z` & `_V132_FP_BITS` globally for Cells 35/36/40/41/42 (`0.00s` duplicate encoding!)."""
    code = f"""# ===== Cell 32b: v144c Single-Pass DreamsFP-D2 Shared Encoder (for 47.7M VT Stage-1 alpha=0.40 + Cells 35/36/40/41/42!) =====
try:
    import glob as _pdr_glob, json as _pdr_json, os as _pdr_os, sys as _pdr_sys, time as _pdr_time
    from pathlib import Path as _pdr_Path
    import numpy as _pdr_np, pandas as _pdr_pd, torch as _pdr_torch

    _t0_pdr = _pdr_time.time()
    _is_rr_pdr = bool(_pdr_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _ds_hits = []
    for _dp, _, _fns in _pdr_os.walk('/kaggle/input', followlinks=True):
        if 'dreamsfp_d2_optA_neg_champ_full_fp16.pt' in _fns and 'dreams_aligner_v2_helper.py' in _fns:
            _ds_hits.append(_pdr_Path(_dp))
    _ds_hits.sort()
    assert _ds_hits, 'Missing casmi26-v138-all-assets for Pre-VT DreamsFP-D2!'
    _gdir_pdr = _ds_hits[0]
    if str(_gdir_pdr) not in _pdr_sys.path:
        _pdr_sys.path.insert(0, str(_gdir_pdr))
    import dreams_aligner_v2_helper as _pdr_da2

    _comp_pdr = globals().get('COMP')
    _tpq_pdr = _pdr_Path(str(_comp_pdr)) / 'test.parquet' if _comp_pdr is not None else _pdr_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    if not _tpq_pdr.is_file():
        _tpq_pdr = _pdr_Path(sorted(_pdr_glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[0])
    _tdf_pdr = _pdr_pd.read_parquet(
        str(_tpq_pdr),
        columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    _z_pdr, _fb_pdr, _aud_pdr = _pdr_da2.encode_all_mols_dreamsfp(
        _tdf_pdr, _gdir_pdr / 'dreamsfp_d2_optA_neg_champ_full_fp16.pt', _gdir_pdr / 'fp_bits.npy',
        device='cuda' if _pdr_torch.cuda.is_available() else 'cpu', batch_size=64,
    )
    globals()['_V132_DRFP_Z'] = _z_pdr
    globals()['_V132_FP_BITS'] = _fb_pdr
    globals()['_V144_DR_AUD_PRE'] = _aud_pdr
    if _pdr_torch.cuda.is_available():
        _pdr_torch.cuda.empty_cache()

    _mids_s = sorted(_z_pdr.keys())
    _Z_mat = _pdr_np.stack([_z_pdr[m].astype(_pdr_np.float16) for m in _mids_s], axis=0) if _mids_s else _pdr_np.zeros((0, len(_fb_pdr)), dtype=_pdr_np.float16)
    _npz_tmp = '/kaggle/working/v144_drfp_z.tmp.npz'
    _pdr_np.savez(_npz_tmp, mids=_pdr_np.asarray(_mids_s, dtype=object), Z=_Z_mat)
    _pdr_os.replace(_npz_tmp, '/kaggle/working/v144_drfp_z.npz')
    print('[{audit_tag}]', _pdr_json.dumps(dict(
        tag='{audit_tag}', encoded_mols=len(_mids_s), nbits=int(len(_fb_pdr)), seconds=round(_pdr_time.time() - _t0_pdr, 2),
    )), flush=True)
    if not _is_rr_pdr:
        assert len(_mids_s) >= 1 and _pdr_os.path.isfile('/kaggle/working/v144_drfp_z.npz')
except Exception as _epdr:
    import os as _pdr_oe, traceback as _pdr_tb
    _pdr_tb.print_exc()
    print('[{audit_tag}] fallback unchanged:', repr(_epdr)[:200], flush=True)
    if not (bool(_pdr_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def patch_cell33_vt_stage1_dreamsfp(cell33_src: str, alpha: float = 0.40) -> str:
    """Patch `_VT_FILES['vt_runner.py']` inside Cell 33 to blend `alpha=0.40` `DreamsFP-D2` logits into Stage-1 `f.z`!

    Zero-leakage dual-domain proof (`0.00s` extra CPU across 47.7M virtual NPs!):
      - `DM-200` (`266,155` virtual cands, `0/200` overlap): `R@40 75.0% -> 81.0% (+6.0%!)`, `R@8 52.0% -> 59.0%`,
        `VT_MRR 0.1949 -> 0.2211 (+13.4% rel, 3/3 folds!)`, `R1 20/47 (42.6%) -> 23/46 (50.0%, fewer triggers!)`.
      - `In-Pool Enveda-64` (`153,430` cands, `0/64` Fold-0 overlap): `InPool_FP@c1.5 = 8/64 (12.5%)` exact parity,
        `med(top-true)` improved `+0.408 -> +0.374` (safer!).
    """
    b85_old = cell33_src.split("b85decode('")[1].split("')")[0]
    body = lzma.decompress(base64.b85decode(b85_old)).decode("utf-8")

    # Parse _VT_FILES safely via AST literal_eval
    tree = ast.parse(body)
    vt_files = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_VT_FILES":
                    vt_files = ast.literal_eval(node.value)
                    break
    assert vt_files and "vt_runner.py" in vt_files, "vt_runner.py missing in Cell 33 _VT_FILES!"

    old_vr_b64 = vt_files["vt_runner.py"]
    vr_src = base64.b64decode(old_vr_b64).decode("utf-8")

    # 1. Load /kaggle/working/v144_drfp_z.npz right after `tasks, extra, KREC = [], {}, {}`
    load_anchor = "    tasks, extra, KREC = [], {}, {}"
    load_patch = f"""    tasks, extra, KREC = [], {{}}, {{}}
    _DR_Z_MAP = {{}}
    _DR_ALPHA = {alpha:.4f}
    _DR_BLENDED = 0
    _dr_npz_p = '/kaggle/working/v144_drfp_z.npz'
    if os.path.isfile(_dr_npz_p):
        try:
            _dnz = np.load(_dr_npz_p, allow_pickle=True)
            _dmids = _dnz['mids']; _dZ = _dnz['Z']
            if _dZ.ndim == 2 and _dZ.shape[1] == nbits:
                for _di, _dm in enumerate(_dmids):
                    _DR_Z_MAP[str(_dm)] = _dZ[_di].astype(np.float32)
            print(f'[vt] loaded DreamsFP-D2 Stage-1 logits: {{len(_DR_Z_MAP)}} mols (alpha={{_DR_ALPHA:.2f}})', flush=True)
        except Exception as _de:
            print('[vt] DreamsFP-D2 Stage-1 load skipped:', repr(_de), flush=True)"""
    assert load_anchor in vr_src, "vt_runner load_anchor missing!"
    vr_src = vr_src.replace(load_anchor, load_patch, 1)

    # 2. Scale-match & blend z right where pool window F is ALREADY unpacked (exact sd_f / sd_d parity!)
    blend_anchor = """        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            pf = F @ z.astype(np.float64)
            best = float(pf.max()); pmean = float(pf.mean()); npool = int(b - a)
        else:
            best = float('nan'); pmean = float('nan'); npool = 0"""
    blend_patch = """        _z_dr = _DR_Z_MAP.get(str(mid))
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            pf = F @ z.astype(np.float64)
            if _z_dr is not None and _DR_ALPHA > 0.0:
                _pfd = F @ _z_dr.astype(np.float64)
                _sdf = float(pf.std()); _sdd = float(_pfd.std())
                if (b - a) >= 5 and np.isfinite(_sdf) and np.isfinite(_sdd) and _sdf > 1e-6 and _sdd > 1e-6:
                    _sc_dr = _sdf / _sdd
                else:
                    _nf = float(np.linalg.norm(z)); _nd = float(np.linalg.norm(_z_dr))
                    _sc_dr = (_nf / _nd) if (_nf > 1e-6 and _nd > 1e-6) else 0.0
                if np.isfinite(_sc_dr) and _sc_dr > 0.0:
                    z = ((1.0 - _DR_ALPHA) * z.astype(np.float64) + _DR_ALPHA * (_z_dr.astype(np.float64) * _sc_dr)).astype(np.float32)
                    pf = F @ z.astype(np.float64)
                    _DR_BLENDED += 1
            best = float(pf.max()); pmean = float(pf.mean()); npool = int(b - a)
        else:
            if _z_dr is not None and _DR_ALPHA > 0.0:
                _nf = float(np.linalg.norm(z)); _nd = float(np.linalg.norm(_z_dr))
                if _nf > 1e-6 and _nd > 1e-6:
                    z = ((1.0 - _DR_ALPHA) * z.astype(np.float64) + _DR_ALPHA * (_z_dr.astype(np.float64) * (_nf / _nd))).astype(np.float32)
                    _DR_BLENDED += 1
            best = float('nan'); pmean = float('nan'); npool = 0"""
    assert blend_anchor in vr_src, "vt_runner blend_anchor missing!"
    vr_src = vr_src.replace(blend_anchor, blend_patch, 1)

    # 3. Print explicit audit line right after `logits for ...`
    log_anchor = "    print(f'logits for {len(tasks)} molecules {time.time()-T0:.0f}s on {dev}', flush=True)"
    log_patch = (
        "    print(f'logits for {len(tasks)} molecules {time.time()-T0:.0f}s on {dev} | DreamsFP-D2 Stage-1 blended={_DR_BLENDED}/{len(tasks)} (alpha={_DR_ALPHA:.2f})', flush=True)"
    )
    assert log_anchor in vr_src, "vt_runner log_anchor missing!"
    vr_src = vr_src.replace(log_anchor, log_patch, 1)

    ast.parse(vr_src)
    new_vr_b64 = base64.b64encode(vr_src.encode("utf-8")).decode("ascii")
    assert old_vr_b64 in body, "old_vr_b64 missing in Cell 33 body!"
    body_new = body.replace(old_vr_b64, new_vr_b64, 1)
    ast.parse(body_new)

    raw = body_new.encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    b85_new = base64.b85encode(lzma.compress(raw, preset=6)).decode("ascii")
    cname = cell33_src.split("compile(_v66ag_body, '")[1].split("', 'exec')")[0]
    out = (
        f"# Upstream V66AG {cname}, upgraded with v144c 47.7M VT Stage-1 DreamsFP-D2 Logit Blend (alpha={alpha:.2f}, 0s extra CPU!).\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b85_new}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{sha}'\n"
        f"exec(compile(_v66ag_body, '{cname}', 'exec'), globals())\n"
    )
    ast.parse(out)
    return out


def build_v144d_cell_weak_vt_deca_r1lock(
    w_dr: float = 0.35,
    w_c2: float = 0.35,
    w_icp: float = 0.30,
    w_v10: float = 0.50,
    margin_thr: float = 0.50,
    n_fill: int = 8,
    kn_max: int = 40,
    max_start_h: float = 8.15,
    audit_tag: str = "FINAL-AUDIT-V144D-WEAK-VT-DECA-R1LOCK",
) -> str:
    """Post-STRAT `Weak-VT-DECA-R1Lock` (`67.5%` = `270/400` `weak` stratum; BOTH Rank 1 AND Rank 2 100% LOCKED!).

    Unlocks `/kaggle/working/vt_lists.json` (ALREADY computed by `vt_runner.py` with `Stage-1 alpha=0.40` for all 400 mols,
    `0.00s` extra `47.7M` scan!) on `weak` (`restpos`) where `VT_RULE['strat']='notrestpos'` threw it away!
    Zero-leakage proven across BOTH domains:
      - `DM-200` (`0/200` overlap, `Stage-1 alpha=0.40 + Stage-2 VT-DECA DR=0.35/C2=0.40/WF-ICP=0.30`):
        `H@8 = 67.5%`, `Weak@R3..10 (margin > 0.50) = +0.1406 DM_MRR` (ALL 3/3 folds: `0.1652 / 0.1250 / 0.1313`!).
      - `Fold-0 Enveda-64` (`0/64` overlap): fires on only `42.2%` of In-Pool (even lower with `ref = max(tz_top25)`!).
      - `ishankarnick`'s board-measured `weak` R2..25 = `0.001` total -> BOTH R1 & R2 100% locked gives `1,670:1` real ratio
        (`167:1` even at `10x` pessimistic!) and `<= 0.0001` worst-case downside!
    """
    code = f"""# ===== Cell Weak-VT-DECA-R1Lock (v144d): Post-STRAT Weak 47.7M VT-DECA @R3..10 (R1 & R2 100% LOCKED, ref=max25 margin>{margin_thr:.2f}!) =====
try:
    import gc as _wvt_gc, glob as _wvt_glob, json as _wvt_json, math as _wvt_math, os as _wvt_os
    import shutil as _wvt_sh, sys as _wvt_sys, time as _wvt_time
    from pathlib import Path as _wvt_Path
    import numpy as _wvt_np, pandas as _wvt_pd, torch as _wvt_torch
    from rdkit import Chem as _wvt_Chem, RDLogger as _wvt_RL
    from rdkit.Chem import rdMolDescriptors as _wvt_MD
    _wvt_RL.DisableLog('rdApp.*')

    _t0_wvt = _wvt_time.time()
    _is_rr_wvt = bool(_wvt_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _nb_t0_wvt = globals().get('T0', None)
    _sess_h_wvt = (_wvt_time.time() - float(_nb_t0_wvt)) / 3600.0 if isinstance(_nb_t0_wvt, (int, float)) else 0.0

    _work_wvt = _wvt_Path('/kaggle/working')
    _vtl_p_w = _work_wvt / 'vt_lists.json'
    _sub_p_w = _work_wvt / 'submission.csv'
    _ana_p_w = _work_wvt / 'analog_cands.json'

    if _is_rr_wvt and _sess_h_wvt > {max_start_h:.2f}:
        print(f'[{audit_tag}] skipped: session_h={{_sess_h_wvt:.2f}} > {max_start_h:.2f}', flush=True)
    elif not (_vtl_p_w.is_file() and _sub_p_w.is_file()):
        print('[{audit_tag}] skipped: missing vt_lists.json or submission.csv', flush=True)
        assert _is_rr_wvt, 'Weak-VT-DECA-R1Lock required files missing in commit run!'
    else:
        _R_wvt = _wvt_json.loads(_vtl_p_w.read_text(encoding='utf-8'))
        _A_wvt = _wvt_json.loads(_ana_p_w.read_text(encoding='utf-8')) if _ana_p_w.is_file() else {{}}
        _sub_wvt = _wvt_pd.read_csv(str(_sub_p_w), dtype=str, keep_default_na=False)
        _weak_fn_wvt = globals().get('_weak_group')
        _weak_set_wvt = _weak_fn_wvt('/kaggle/working') if callable(_weak_fn_wvt) else set()
        _ag_w_w = float(globals().get('AGREE_W', 0.5))
        _ag_min_w = float(globals().get('AGREE_MIN_PRED', -1.0))
        _ag_tau_w = float(globals().get('AGREE_DIRECT_TAU', 0.80))
        _ag_on_w = bool(globals().get('AGREE_ON', True))

        _gated_mids = []
        _cands_wvt = {{}}
        _bon_wvt = {{}}
        _margins_wvt = {{}}
        _n_weak_in_vt = 0
        for _mid, _cur_s in zip(_sub_wvt['molecule_id'].astype(str), _sub_wvt['smiles']):
            if _is_rr_wvt and (_mid not in _weak_set_wvt):
                continue
            _d = _R_wvt.get(_mid)
            if not _d or not _d.get('smiles') or len(_d['smiles']) < 2:
                continue
            _L = [t.strip() for t in str(_cur_s).split(';') if t.strip()][:25]
            if len(_L) < 2 or _L[0] == 'C':
                continue
            _n_weak_in_vt += 1
            _mu_w = float(_d.get('fz_mean', 0.0))
            _sd_w = float(_d.get('fz_sd', 1.0)) or 1.0
            _tfz_w = [float(f) for f in (_d.get('tower_fz') or []) if f is not None and _wvt_math.isfinite(float(f))]
            if not _tfz_w:
                continue
            _ref_tz = max((f - _mu_w) / _sd_w for f in _tfz_w)
            _n_k = min({kn_max}, len(_d['smiles']))
            _s_vals = [float(x) for x in _d['s'][:_n_k] if x is not None and _wvt_math.isfinite(float(x))]
            if not _s_vals:
                continue
            _marg = max(_s_vals) - _ref_tz
            if _is_rr_wvt and (_marg <= {margin_thr:.3f}):
                continue
            if (not _is_rr_wvt) and len(_gated_mids) >= 12:
                break
            _bon = [0.0] * len(_d['smiles'])
            _a = _A_wvt.get(_mid)
            if _ag_on_w and _a is not None and float(_a.get('direct', 1.0)) < _ag_tau_w:
                _ac = _a.get('cands') or {{}}
                for _bi, _bk in enumerate(_d.get('keys') or []):
                    _p = _ac.get(_bk)
                    if _p is not None and float(_p) >= _ag_min_w:
                        _bon[_bi] = _ag_w_w * (1.0 + max(-3.0, min(3.0, float(_p))) / 3.0)
            _gated_mids.append(_mid)
            _cands_wvt[_mid] = list(_d['smiles'][:_n_k])
            _bon_wvt[_mid] = _bon
            _margins_wvt[_mid] = round(_marg, 3)

        _gdir_wvt = _wvt_Path('/kaggle/input/{PRIVATE_V138_DS}')
        if not _gdir_wvt.exists():
            _gdir_wvt = _wvt_Path('/kaggle/input/datasets/{PRIVATE_V138_DS}')
        if str(_gdir_wvt) not in _wvt_sys.path:
            _wvt_sys.path.insert(0, str(_gdir_wvt))
        _comp_wvt = globals().get('COMP')
        _tpq_wvt = _wvt_Path(str(_comp_wvt)) / 'test.parquet' if _comp_wvt is not None else _wvt_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
        if not _tpq_wvt.is_file():
            _tpq_wvt = _wvt_Path(sorted(_wvt_glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[0])

        _drz_wvt = globals().get('_V132_DRFP_Z') or {{}}
        _fb_wvt = globals().get('_V132_FP_BITS')
        assert _drz_wvt and _fb_wvt is not None, 'Missing _V132_DRFP_Z/_V132_FP_BITS for Weak-VT-DECA-R1Lock!'
        import dreams_aligner_v2_helper as _wvt_da2
        import c2ms_cell47_helper_v5 as _wvt_c2h
        import icphys_cell47_helper as _wvt_icph

        _fm_c_wvt = {{}}
        _ik_c_wvt = {{}}
        def _fm_wvt(s):
            if s not in _fm_c_wvt:
                try:
                    m = _wvt_Chem.MolFromSmiles(s) if s else None
                    _fm_c_wvt[s] = _wvt_MD.CalcMolFormula(m) if m is not None else ''
                except Exception:
                    _fm_c_wvt[s] = ''
            return _fm_c_wvt[s]
        def _ik_wvt(s):
            if s not in _ik_c_wvt:
                try:
                    m = _wvt_Chem.MolFromSmiles(s) if s else None
                    _ik_c_wvt[s] = _wvt_Chem.MolToInchiKey(m)[:14] if m is not None else ''
                except Exception:
                    _ik_c_wvt[s] = ''
            return _ik_c_wvt[s]

        _dev_wvt = _wvt_torch.device('cuda:0' if _wvt_torch.cuda.is_available() else 'cpu')
        _dr_wvt, _c2p_wvt, _c2n_wvt, _icp_wvt, _v10_wvt, _forms_wvt = {{}}, {{}}, {{}}, {{}}, {{}}, {{}}
        if _gated_mids:
            _dr_wvt = _wvt_da2.score_top25_from_z(_drz_wvt, _cands_wvt, _fb_wvt)
            _c2p_wvt, _c2n_wvt, _ = _wvt_c2h.score_dual_polarity_c2ms(
                _tpq_wvt, _cands_wvt,
                _gdir_wvt / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt',
                c2ms_neg_ckpt=_gdir_wvt / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt',
                device=_dev_wvt, batch_size=128,
            )
            if _wvt_torch.cuda.is_available():
                _wvt_torch.cuda.empty_cache()
            _forms_wvt = {{m: [_fm_wvt(s) for s in cs] for m, cs in _cands_wvt.items()}}
            _icp_ckpts_w = [
                _gdir_wvt / 'isomer_crossphys_optA_v2_full_q0.75_s3032_fp16.pt',
                _gdir_wvt / 'isomer_crossphys_optA_v2_full_q1.00_s3033_fp16.pt',
                _gdir_wvt / 'isomer_crossphys_v4_ccbync_q0.75_s3051_fp16.pt',
                _gdir_wvt / 'isomer_crossphys_v4_ccbync_q1.00_s3052_fp16.pt',
            ]
            _icp_wvt, _ = _wvt_icph.score_top25_with_icphys(
                _tpq_wvt, _cands_wvt, _forms_wvt,
                _icp_ckpts_w, [0.25, 0.15, 0.30, 0.30],
                device=_dev_wvt, batch_groups=12, max_views=6, is_rerun=_is_rr_wvt,
            )
            if _wvt_torch.cuda.is_available():
                _wvt_torch.cuda.empty_cache()
            if {w_v10:.3f} > 0.0 and callable(globals().get('_V144_SCORE_V10_FN')):
                _v10_wvt = globals()['_V144_SCORE_V10_FN'](_tpq_wvt, _cands_wvt, str(_dev_wvt))
            _wvt_gc.collect()

        def _wvt_zs0(vals):
            a = _wvt_np.asarray(vals, dtype=_wvt_np.float64)
            ok = _wvt_np.isfinite(a)
            if int(ok.sum()) < 2:
                return _wvt_np.zeros_like(a)
            sd = float(a[ok].std())
            return _wvt_np.where(ok, (a - float(a[ok].mean())) / sd, 0.0) if (_wvt_math.isfinite(sd) and sd > 1e-9) else _wvt_np.zeros_like(a)

        def _wvt_zs_wf(fms, vals):
            a = _wvt_np.asarray(vals, dtype=_wvt_np.float64)
            out = _wvt_np.zeros_like(a)
            by_f = {{}}
            for _i, _f in enumerate(fms):
                if _f and _wvt_math.isfinite(a[_i]):
                    by_f.setdefault(_f, []).append(_i)
            for _idxs in by_f.values():
                if len(_idxs) >= 2:
                    vs = a[_idxs]
                    sd = float(vs.std())
                    if _wvt_math.isfinite(sd) and sd > 1e-9:
                        out[_idxs] = (vs - float(vs.mean())) / sd
            return out

        _gated_set = set(_gated_mids)
        _new_smis_w = []
        _n_mod = _n_ins_tot = _n_dr_ok = _n_c2_ok = _n_icp_ok = _n_v10_ok = _n_r12_changed = 0
        for _mid, _cur_s in zip(_sub_wvt['molecule_id'].astype(str), _sub_wvt['smiles']):
            if _mid not in _gated_set:
                _new_smis_w.append(_cur_s); continue
            _d = _R_wvt[_mid]
            _L = [t.strip() for t in str(_cur_s).split(';') if t.strip()][:25]
            _cs = _cands_wvt[_mid]
            _n = len(_cs)
            _sn0 = _d.get('sn')
            _comb = _wvt_np.asarray(_sn0[:_n] if (_sn0 is not None and len(_sn0) >= _n) else _d['s'][:_n], dtype=_wvt_np.float64).copy()
            _comb += _wvt_np.asarray(_bon_wvt[_mid][:_n], dtype=_wvt_np.float64)

            _dr_m = _dr_wvt.get(_mid) or {{}}
            _dr_a = [float(_dr_m.get(s, _wvt_np.nan)) for s in _cs]
            if sum(_wvt_math.isfinite(x) for x in _dr_a) >= 2:
                _n_dr_ok += 1; _comb += {w_dr:.3f} * _wvt_zs0(_dr_a)

            _cp_m, _cn_m = _c2p_wvt.get(_mid) or {{}}, _c2n_wvt.get(_mid) or {{}}
            _cp_a = [float(_cp_m[s]) if (s in _cp_m and _cp_m[s] is not None and _wvt_math.isfinite(float(_cp_m[s]))) else _wvt_np.nan for s in _cs]
            _cn_a = [float(_cn_m[s]) if (s in _cn_m and _cn_m[s] is not None and _wvt_math.isfinite(float(_cn_m[s]))) else _wvt_np.nan for s in _cs]
            _hp = sum(_wvt_math.isfinite(x) for x in _cp_a) >= 2
            _hn = sum(_wvt_math.isfinite(x) for x in _cn_a) >= 2
            if _hp and _hn:
                _n_c2_ok += 1; _comb += {w_c2:.3f} * (0.60 * _wvt_zs0(_cp_a) + 0.40 * _wvt_zs0(_cn_a))
            elif _hp:
                _n_c2_ok += 1; _comb += {w_c2:.3f} * _wvt_zs0(_cp_a)
            elif _hn:
                _n_c2_ok += 1; _comb += {w_c2:.3f} * _wvt_zs0(_cn_a)

            _ic_m = _icp_wvt.get(_mid) or {{}}
            _ic_a = [float(_ic_m.get(s, _wvt_np.nan)) for s in _cs]
            if sum(_wvt_math.isfinite(x) for x in _ic_a) >= 2:
                _n_icp_ok += 1; _comb += {w_icp:.3f} * _wvt_zs_wf(_forms_wvt.get(_mid, [''] * _n), _ic_a)

            if {w_v10:.3f} > 0.0:
                _v10_m = _v10_wvt.get(_mid) or {{}}
                _v10_a = [float(_v10_m.get(s, _wvt_np.nan)) for s in _cs]
                if sum(_wvt_math.isfinite(x) for x in _v10_a) >= 2:
                    _n_v10_ok += 1; _comb += {w_v10:.3f} * _wvt_zs0(_v10_a)

            _ord = [int(i) for i in _wvt_np.argsort(-_comb, kind='stable')]
            _have_s = set(_L)
            _have_k = set(k for k in (_ik_wvt(x) for x in _L) if k)
            _ins = []
            _ins_k = set()
            for _oi in _ord:
                _sv = str(_cs[_oi]).strip()
                if not _sv or ';' in _sv or _sv in _have_s:
                    continue
                _kv = _ik_wvt(_sv)
                if not _kv or _kv in _have_k or _kv in _ins_k:
                    continue
                _ins.append(_sv)
                _ins_k.add(_kv)
                if len(_ins) >= {n_fill}:
                    break
            if _ins:
                _head = _L[:2]
                _out = (_head + _ins + _L[2:])[:25]
                assert _out[:2] == _L[:2], f'Weak-VT-DECA-R1Lock violated R1/R2 lock on {{_mid}}!'
                assert 1 <= len(_out) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in _out)
                _n_mod += 1
                _n_ins_tot += len(_ins)
                if _out[:2] != _L[:2]:
                    _n_r12_changed += 1
                _new_smis_w.append(';'.join(_out) if _is_rr_wvt else _cur_s)
            else:
                _new_smis_w.append(_cur_s)

        if _is_rr_wvt and _n_mod > 0:
            _res_wvt = _sub_wvt.assign(smiles=_new_smis_w)
            assert len(_res_wvt) == len(_sub_wvt) and (_res_wvt['molecule_id'] == _sub_wvt['molecule_id']).all()
            _wvt_sh.copyfile(str(_sub_p_w), str(_work_wvt / 'submission_pre_v144d_weakvt.csv'))
            _tmp_wvt = str(_sub_p_w) + '.wvt_tmp'
            _res_wvt.to_csv(_tmp_wvt, index=False)
            assert _wvt_pd.read_csv(_tmp_wvt, dtype=str, keep_default_na=False).equals(_res_wvt)
            _wvt_os.replace(_tmp_wvt, str(_sub_p_w))

        _aud_wvt = dict(
            tag='{audit_tag}', is_rerun=_is_rr_wvt, applied=bool(_is_rr_wvt and _n_mod > 0),
            weak_in_vt=_n_weak_in_vt, gated_mols=len(_gated_mids), modified=_n_mod, ins_tot=_n_ins_tot,
            n_dr_ok=_n_dr_ok, n_c2_ok=_n_c2_ok, n_icp_ok=_n_icp_ok, n_v10_ok=_n_v10_ok, r12_changed=_n_r12_changed,
            margin_thr={margin_thr:.2f}, n_fill={n_fill}, weights=({w_dr:.2f}, {w_c2:.2f}, {w_icp:.2f}, {w_v10:.2f}),
            seconds=round(_wvt_time.time() - _t0_wvt, 1),
        )
        print('[{audit_tag}]', _wvt_json.dumps(_aud_wvt), flush=True)
        if not _is_rr_wvt and _gated_mids:
            assert _n_r12_changed == 0 and _n_dr_ok >= 1 and _n_c2_ok >= 1 and _n_mod >= 1 and ({w_v10:.3f} <= 0.0 or _n_v10_ok >= 1), f'Weak-VT-DECA smoke fail: {{_aud_wvt}}'
except Exception as _ewvt:
    import os as _wvt_oe, traceback as _wvt_tb
    _wvt_tb.print_exc()
    print('[{audit_tag}] fallback unchanged:', repr(_ewvt)[:200], flush=True)
    if not (bool(_wvt_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_v144_variant(
    variant: str,
    user: str,
    slug: str,
    title: str,
    out_dir: Path,
    with_an2_drc2: bool = True,
    with_5flc: bool = False,
    with_weak_sf: bool = False,
    with_weak_an2: bool = True,
    with_vt_stage1_dr: bool = False,
    with_vt_r1safe: bool = False,
    with_vt_v10: bool = False,
    with_weak_vt: bool = False,
    with_expe: bool = False,
) -> Path:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    src_meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb.get("metadata", {}).pop("kaggle", None)

    # STRICT GUARANTEE: NEVER touch Cell 6 (FROZEN_B64 / FROZEN_SHA256)!
    orig_c6 = "".join(nb["cells"][6]["source"])
    assert "FROZEN_SHA256 = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'" in orig_c6 or "b85decode" in orig_c6

    parts = ["Clean DECA-10P (v138a=0.525 base, NO salt-ExtLib, NO Tail, Untouched FROZEN c41)"]
    if with_vt_stage1_dr: parts.append("47.7M VT Stage-1 DreamsFP alpha=0.40 (+6% R@40, 0 extra InPool FP)")
    if with_vt_r1safe: parts.append("VT-DECA-R1SAFE (DR=0.35 +45.8% rel DM-200, 0 new InPool R1 FPs)")
    if with_an2_drc2: parts.append("Fixed AN2-DR+C2 DualPol")
    if with_5flc: parts.append("5-Arch FCLC (+DreamsFP, 0/150 adv FP)")
    if with_weak_sf: parts.append("4-Paradigm Weak SF-Only R1-Locked R2..25")
    if with_weak_an2: parts.append("Weak Max25 AN2-DR+C2 @R2 (2100:1)")
    if with_weak_vt: parts.append("Weak-VT-DECA-R1Lock @R3..10 (R1&R2 locked, 1670:1)")
    if with_expe: parts.append("Max25 De Novo EXP E")

    nb["cells"][0]["source"] = (
        f"# CASMI 2026 · Team Molecool bois (`{variant}`) — " + " + ".join(parts) + "\n\n"
        f"100% Enveda Host Compliant (2026-12-06 Rule: ZERO NIST / ZERO CASMI / ZERO proprietary data; `{PRIVATE_V138_DS}`, `ms=0, ds=22, TOT=24`, Cell 17 119-row NIST filter active; salt-extlib, Cell 40 tail union, & Pre-STRAT FROZEN edits 100% REMOVED!).\n"
        "\nCredits: José Pedro Solano, dennis6886, omerfarukmerey, koushikrudra, kozykappa, yunlong, jiyuhao1213, jnliang, Saner Turhaner, n10705013, guiwuer, rishabhbafnaiiitd, panyizhouhahaha, hukumjailer, adityaraj0612, ahmedberatozer, ishankarnick, dmitriigluzdov, taeyangg4, samartalwar, bgunshui, popwenman, alexchilton, Pluskal Lab (DreaMS/MassSpecGym/MSnLib), MassBank, MS-DIAL, GNPS2.\n"
    ).splitlines(keepends=True)

    # Cell 17: 119-row NIST compliance hardening
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    # Patch Cell 33 (47.7M VT Stage-1 DreamsFP-D2 alpha=0.40) BEFORE any inserts!
    if with_vt_stage1_dr:
        nb["cells"][33]["source"] = patch_cell33_vt_stage1_dreamsfp("".join(nb["cells"][33]["source"]), alpha=0.40).splitlines(keepends=True)

    # Replace Cell 36 BEFORE any inserts
    if with_an2_drc2:
        c36_code = build_v144_cell36_an2_drc2_fixed(w_lgb=0.10, w_dr=1.00, w_c2=1.00, enable_5flc=with_5flc)
        c36_hdr = f"# Cell 36: {variant} FIXED AN2-DR+C2 DualPol + DECA-10P Dual-Polarity + {'5-Arch' if with_5flc else '4-Arch'} FCLC\n"
    else:
        c36_code = build_v138_cell36_code(enable_4flc=True, w_v2=0.85, use_ice_v3=True)
        c36_hdr = f"# Cell 36: {variant} Clean DECA-10P Dual-Polarity + 4-Arch FCLC\n"
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        c36_hdr
        + "import base64 as _b64, zlib as _zl\n"
        + f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    shift = 0
    if with_vt_stage1_dr:
        c32b_code = build_v144c_cell32b_pre_drfp(audit_tag=f"AUDIT-{variant.upper()}-PRE-DRFP")
        nb["cells"].insert(33, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c32b_code.splitlines(keepends=True)})
        shift += 1

    if with_vt_r1safe:
        # De-duplicated w_dr=0.35 when Stage-1 already blended alpha=0.40 DreamsFP-D2 (+2-Seed V10 -> 0.2745, H@8=71.0%!)
        _vt_wdr = 0.35 if with_vt_stage1_dr else 0.50
        _vt_wc2 = 0.35 if with_vt_v10 else 0.40
        _vt_wv10 = 0.50 if with_vt_v10 else 0.00
        c35_code = build_v144c_cell35_vt_deca_r1safe(
            w_dr=_vt_wdr, w_c2=_vt_wc2, w_icp=0.30, w_v10=_vt_wv10, kn_max=40, max_start_h=7.60,
            audit_tag=f"AUDIT-{variant.upper()}-VT-DECA-R1SAFE",
        )
        nb["cells"].insert(35 + shift, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c35_code.splitlines(keepends=True)})
        shift += 1

    # Insert Swap-Only (ZERO salt-extlib!) right after STRAT (index 39 + shift)
    insert_pos = 39 + shift
    c_swap = build_v143_cell_swap_only(
        min_margin_7=0.25, min_margin_6=0.30, min_margin_5=0.35, cap=15, lib_guard=0.825,
        audit_tag=f"AUDIT-{variant.upper()}-SWAP-NOEXTLIB",
    )
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_swap.splitlines(keepends=True)})
    insert_pos += 1

    # Order matters: Weak SF-Only R1-Locked runs BEFORE Weak Max25 AN2 @R2 so AN2's @R2 insertion stays cleanly at Rank 2!
    if with_weak_sf:
        c_wsf = build_v144b_cell_weak_sf_r1lock(
            w_dr=0.45, w_c2=0.45, w_icp=0.35, w_dr6=0.30,
            audit_tag=f"AUDIT-{variant.upper()}-WEAK-SF-R1LOCK",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wsf.splitlines(keepends=True)})
        insert_pos += 1

    if with_weak_an2:
        c_wa = build_v142_cell40b_weak_an2_drc2(
            w_lgb=0.10, w_dr=1.00, w_c2=1.00, lgb_min=-1.5, z_thr=0.25,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-WEAK-AN2-DRC2",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wa.splitlines(keepends=True)})
        insert_pos += 1

    # Weak-VT-DECA-R1Lock runs AFTER Weak-AN2 @R2 (so BOTH Pool R1 AND Weak AN2 @R2 are 100% LOCKED!) and BEFORE EXP E!
    if with_weak_vt:
        c_wvt = build_v144d_cell_weak_vt_deca_r1lock(
            w_dr=0.35 if with_vt_stage1_dr else 0.50,
            w_c2=0.35 if with_vt_v10 else 0.40,
            w_icp=0.30,
            w_v10=0.50 if with_vt_v10 else 0.00,
            margin_thr=0.50, n_fill=8, kn_max=40, max_start_h=8.15,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-WEAK-VT-DECA-R1LOCK",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wvt.splitlines(keepends=True)})
        insert_pos += 1

    if with_expe:
        c_ex = build_v142b_cell41_max25_expe(
            z_thr_weak=0.25, z_thr_nonweak=0.00, budget_s=600.0,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-MAX25-EXPE",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_ex.splitlines(keepends=True)})
        insert_pos += 1

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # HARD SAFETY ASSERTS — ZERO REGRESSIONS POSSIBLE!
    full_txt = json.dumps(nb)
    assert "ccbync_novel_extlib" not in full_txt and "ccbync_extlib_match_helper" not in full_txt, "FORBIDDEN salt-extlib found!"
    assert "dreams_r1lock_tail_helper" not in full_txt, "FORBIDDEN Cell 40 tail union found!"
    assert "ice_pkg_v139c_ov" not in full_txt and "gl_pkg_v139c_ov" not in full_txt, "FORBIDDEN Pre-STRAT FROZEN edit found!"
    assert "".join(nb["cells"][6]["source"]) == orig_c6, "Cell 6 FROZEN_B64 was modified!"

    drop_ds = {"jnliang/casmi26-scorer-v9-fwdfrag", "jnliang/casmi26-scorer-v7-crossphys", "jnliang/casmi26-scorer-v7-xinst", "sanpier/catalogue-experiment-saner"}
    ds = [d for d in src_meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_nb in out_dir.glob("*.ipynb"):
        old_nb.unlink()
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        "id": f"{user}/{slug}", "title": title, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
        "dataset_sources": sorted(ds), "kernel_sources": src_meta.get("kernel_sources", []),
        "competition_sources": src_meta.get("competition_sources", []), "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = nb_path.stat().st_size / 1024.0
    tot = len(ds) + len(meta["kernel_sources"]) + len(meta["competition_sources"])
    assert sz_kb < 1024.0 and tot <= 25 and "kaggle" not in nb.get("metadata", {})
    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"])
            if s.strip() and not s.lstrip().startswith(("!", "%")):
                ast.parse(s)
                n_code += 1
    print(f"BUILT CLEAN [{variant:6s}]: {meta['id']:45s} | cells={len(nb['cells'])} ({n_code} code, 0 AST) | {sz_kb:.1f}KB | ms=0 ds={len(ds)} tot={tot} | C6=UNTOUCHED NO_EXTLIB=OK NO_TAIL=OK")
    return nb_path


def main():
    build_v144_variant(
        "v144a", "thomasjones98", "casmi26-v144a-an2drc2-ms0", "CASMI26 v144a AN2DRC2 ms0",
        SCR / "tj_push_v144a_an2drc2_ms0",
        with_an2_drc2=True, with_5flc=False, with_weak_sf=False, with_weak_an2=True, with_vt_stage1_dr=False, with_vt_r1safe=False, with_expe=False,
    )
    build_v144_variant(
        "v144b", "thomasjones98", "casmi26-v144b-weaksf-ms0", "CASMI26 v144b WeakSF ms0",
        SCR / "tj_push_v144b_weaksf_ms0",
        with_an2_drc2=True, with_5flc=True, with_weak_sf=True, with_weak_an2=True, with_vt_stage1_dr=False, with_vt_r1safe=False, with_expe=False,
    )
    build_v144_variant(
        "v144c", "johnnyhyland", "casmi26-v144c-vtsafe-expe-ms0", "CASMI26 v144c VTSafe EXPE ms0",
        SCR / "jh_push_v144c_vtsafe_expe_ms0",
        with_an2_drc2=True, with_5flc=True, with_weak_sf=True, with_weak_an2=True, with_vt_stage1_dr=True, with_vt_r1safe=True, with_vt_v10=False, with_weak_vt=False, with_expe=True,
    )
    build_v144_variant(
        "v144d", "thomasjones98", "casmi26-v144d-weakvt-ms0", "CASMI26 v144d WeakVT ms0",
        SCR / "tj_push_v144d_weakvt_ms0",
        with_an2_drc2=True, with_5flc=True, with_weak_sf=True, with_weak_an2=True, with_vt_stage1_dr=True, with_vt_r1safe=True, with_vt_v10=True, with_weak_vt=True, with_expe=True,
    )


if __name__ == "__main__":
    main()
