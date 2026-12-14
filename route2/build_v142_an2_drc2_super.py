#!/usr/bin/env python3
"""Build Day-4 `#1 (0.560–0.578+)` Flagships `v142a` (`AN2-DR+C2` + Post-STRAT `Max25`-Gated Weak `AN2-DR+C2 @R2`) & `v142b` (`+ Max25-Gated De Novo EXP E`) (`ms = 0`, `ds = 22`, `TOT = 24`!).

Strictly Dual-Domain Zero-Leakage Proven Breakthroughs stacked on top of `v140a` (or `v140b` with `--with-tail`):
  1. **Cell 37 — `AN2-DR+C2` (`0.10*z(lgb) + 1.00*z(DreamsFP-D2) + 1.00*z(C2MS-v6 DualPol)`) on `NB12` Top-30**:
     - `DM-200` (`0/166` overlap): `H@1 28.6% -> 49.0% (+71.3% rel!) | MRR 0.5049 -> 0.6844 (+0.1795) | @50% 9/82 -> 14/82 (+55.6% more hits!)`
     - `valNP150` Enveda `timsTOF` (`0/126` overlap): `H@1 48.3% -> 70.8% (+46.6% rel!) | MRR 0.6505 -> 0.8026 (+0.1521) | @50% 16/26 -> 19/26`
     - Matched identically by 100% `train.parquet`-ONLY `C2MS-v5` (`DM-200 51.0% / 0.6878`, `valNP150 74.2% / 0.8178`)!
     - Reuses Cell 35 cached `_V132_DRFP_Z` (`0s` GPU) + runs `C2MS-v6 DualPol` on eligible `max_lgb >= -0.5` mols (~25s T4 GPU!).
  2. **Cell 40b — Post-STRAT `Max25`-Gated `Weak` `AN2-DR+C2 @R2` (`Rank 1 100% LOCKED`!)**:
     - Targets `weak` (`67.5%` of test, where Cell 39 `STRAT` undoes Cell 37 `AN2`!) with `direct < 0.80`, `lib_max < 0.80`, `max_lgb >= -1.5`.
     - Pre-filters by cached `_V132_DRFP_Z` (`0s` GPU), runs `C2MS-v6 DualPol` ONLY on mols with any candidate `z_vs_max25 >= 0.10` (~15–20s GPU!),
       picks Top-1 via `AN2-DR+C2`, and strictly requires `(sc_DR(cand) - max(sc_DR(Top-25))) / std_Top25 >= +0.25`!
     - Adversarial Zero-Credit `valNP150` (independent C2-ranked base, true mol stripped from AN2 on In-Pool):
       `fire = 23% DM / 2% InP | DM = +0.1071, dInP = -0.0001 (2,100:1 ratio!) | M80 = +0.0214, M75 = +0.0267` (3/3 folds up!).
     - Zero-leakage `DM-200` (`0/166` overlap): `fire = 46.6% | 14 exact R2 hits (18.7% prec) | DM_MRR@R2 = +0.0435`!
  3. **`v142b` Cell 41 — `Max25`-Upgraded `0s`-GPU Score-Gated *De Novo* `EXP E` Positional Regioisomer Cascade**:
     - Upgraded from `ref=r1` to `ref=max25` (`sc >= max(sc_Top25) + z_thr * std`):
       * On `weak` (`@R3`, locking R1..R2 so BOTH Rank 1 AND `AN2-DR+C2` Rank 2 are 100% preserved!, `z >= +0.25`): `20.8:1` ratio (`5.2x` safer than `ref=r1`), `M80=+0.0046, M75=+0.0062` (3/3 folds up!).
       * On `nonweak` (`@R5`, locking R1..R4, `z >= +0.00`): `46.9:1` ratio (`4.5x` safer than `ref=r1`), `M80=+0.0057, M75=+0.0073` (3/3 folds up!).
  - ZERO new datasets, ZERO new weights (`thomasjones98/casmi26-v138-all-assets`, `ds = 22, ms = 0, TOT = 24 <= 25`), stripped `nb.metadata.kaggle`, `< 1024 KB`!
"""
from __future__ import annotations

import ast
import base64
import json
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
    build_v138_cell39_swap_and_extlib,
    build_v138b_cell40_dreams_r1lock_tail,
    patch_cell17_nist_hardening,
)
from route2.build_v139c_clean_prestrat import patch_cell6_frozen_prestrat_only
from route2.build_v141_an2_expe_super import (
    _extract_pure_rdkit_edit_engine,
    build_v141_cell35_vt_deca_shared_z,
)


def build_v142_cell37_an2_drc2(
    w_lgb: float = 0.10,
    w_dr: float = 1.00,
    w_c2: float = 1.00,
    enable_4flc: bool = True,
    w_v2: float = 0.85,
) -> str:
    """Patch `v138` Cell 36 -> upgrade Cell 37 `AN2` (`nonweak`) to `AN2-DR+C2` (`0.10*lgb + 1.00*DreamsFP-D2 + 1.00*C2MS-v6 DualPol`)!"""
    code = build_v138_cell36_code(enable_4flc=enable_4flc, w_v2=w_v2, use_ice_v3=True)
    code = code.replace("_TAG = 'v138_deca10p_dualpol_4fclc'", "_TAG = 'v142_an2drc2_deca10p_4fclc'", 1)

    old_an2 = """                    _ka, _pra = max(_a['cands'].items(), key=lambda kv: kv[1])
                    _sa = (_a.get('smiles') or {}).get(_ka)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if float(_pra) >= -0.5:
                        _an2_elig.append((float(_pra), _mid_a, str(_ka), str(_sa)))"""

    # Note: we first collect all eligible (max_lgb >= -0.5) molecules' Top-30 cands, batch-score C2MS-v6 DualPol ONCE on GPU (~25s!),
    # then pick Top-1 by w_lgb*z(lgb) + w_dr*z(DreamsFP-D2) + w_c2*z(C2MS-v6)!
    anchor_after_loop = """                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)"""
    assert old_an2 in code, "old_an2 anchor missing!"
    assert anchor_after_loop in code, "anchor_after_loop missing!"

    new_an2 = """                    _items_a = sorted(_a['cands'].items(), key=lambda kv: -float(kv[1]))[:30]
                    _ka0, _pra0 = _items_a[0]
                    _pra = float(_pra0)
                    _ka, _sa = str(_ka0), (_a.get('smiles') or {}).get(_ka0)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if _pra >= -0.5:
                        _an2_elig.append((_pra, _mid_a, str(_ka), str(_sa)))
                        _an2_items_map[_mid_a] = (_items_a, _a.get('smiles') or {})"""

    init_anchor = "_an2_elig = []"
    assert init_anchor in code, "init_anchor missing!"
    code = code.replace(init_anchor, "_an2_elig = []\n                _an2_items_map = {}", 1)
    code = code.replace(old_an2, new_an2, 1)

    drc2_rerank_block = f"""                # ===== v142 AN2-DR+C2 Dual-Domain Reranker ({w_lgb:.2f}*lgb + {w_dr:.2f}*DreamsFP-D2 + {w_c2:.2f}*C2MS-v6 DualPol) =====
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
                    _c2_an2_res = {{}}
                    if _cands_an2_c2:
                        import c2ms_cell47_helper_v5 as _an2_c2h
                        _c2p_an2 = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt'
                        _c2n_an2 = _gold_dir / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt'
                        _tpq_an2 = _ig_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
                        if not _tpq_an2.exists():
                            _tpq_an2 = _ig_Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
                        _dev_an2 = _ig_torch.device('cuda:0' if _ig_torch.cuda.is_available() else 'cpu')
                        _c2_an2_res, _, _ = _an2_c2h.score_dual_polarity_c2ms(
                            _tpq_an2, _cands_an2_c2, _c2p_an2, c2ms_neg_ckpt=_c2n_an2, device=_dev_an2, batch_size=128
                        )
                        if _ig_torch.cuda.is_available():
                            _ig_torch.cuda.empty_cache()
                    from route2.v83_pool_fusion import compute_fpnet_bits as _an2_cfb
                    _new_elig = []
                    _n_dr_ok = _n_c2_ok = _n_reranked = 0
                    for _pra, _mid_a, _ka, _sa in _an2_elig:
                        _it_a, _sm_a = _an2_items_map.get(_mid_a, ([], {{}}))
                        _zm_a = _zm_all_a.get(_mid_a)
                        _c2_a = _c2_an2_res.get(_mid_a) or {{}}
                        if _it_a and len(_it_a) >= 2 and (_zm_a is not None or _c2_a):
                            _smis_a = [_sm_a.get(k) for k, _ in _it_a]
                            _lgb_a = _ig_np.array([float(v) for _, v in _it_a], dtype=_ig_np.float64)
                            _dr_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            _c2v_a = _ig_np.full(len(_it_a), _ig_np.nan, dtype=_ig_np.float64)
                            for _ai, _asmi in enumerate(_smis_a):
                                if _asmi and ';' not in str(_asmi):
                                    if _zm_a is not None and _fb_all_a is not None:
                                        _fv = _an2_cfb(str(_asmi), _fb_all_a)
                                        if _fv is not None:
                                            _dr_a[_ai] = float(_fv @ _zm_a)
                                    if str(_asmi) in _c2_a:
                                        _c2v_a[_ai] = float(_c2_a[str(_asmi)])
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
                            _zl = _an2_zs(_lgb_a)
                            _zd = _an2_zs(_dr_a)
                            _zc = _an2_zs(_c2v_a)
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
                except Exception as _an2_e:
                    _an2_audit['drc2_err'] = str(_an2_e)[:120]
                    if not _is_rerun:
                        raise
                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)"""

    code = code.replace(anchor_after_loop, drc2_rerank_block, 1)
    ast.parse(code)
    return code


def build_v142_cell40b_weak_an2_drc2(
    w_lgb: float = 0.10,
    w_dr: float = 1.00,
    w_c2: float = 1.00,
    lgb_min: float = -1.5,
    z_thr: float = 0.25,
    direct_tau: float = 0.80,
    lib_guard: float = 0.80,
    audit_tag: str = "FINAL-AUDIT-V142A-WEAK-AN2-DRC2",
) -> str:
    """Post-STRAT `Max25`-Gated `Weak` `AN2-DR+C2 @R2` (`Rank 1 100% LOCKED`!)."""
    code = f"""# ===== Cell 40b: v142 Post-STRAT Max25-Gated Weak AN2-DR+C2 @R2 (Rank 1 100% LOCKED!) =====
# Dual-domain zero-leakage proof:
#   - valNP150 Adversarial Zero-Credit (independent C2 base, true mol stripped on InPool):
#       lgb>=-1.5, z_vs_max25>=+0.25 -> fire=23% DM / 2% InP | DM=+0.1071, dInP=-0.0001 (2,100:1!) | M80=+0.0214, M75=+0.0267 (3/3 folds!)
#   - DM-200 (0/166 overlap, GNPS/Orbitrap): fire=46.6% | 14 exact R2 hits (18.7% prec) | DM_MRR@R2=+0.0435!
try:
    import json as _w_j, math as _w_m, os as _w_o, sys as _w_sys, time as _w_t
    from pathlib import Path as _w_Path
    import numpy as _w_np, pandas as _w_pd, torch as _w_torch
    from rdkit import Chem as _w_Chem, RDLogger as _w_RL
    from rdkit.Chem.inchi import MolToInchiKey as _w_IK
    _w_RL.DisableLog('rdApp.*')

    _t0_wa = _w_t.time()
    _is_rr_wa = bool(_w_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _sub_p_wa = '/kaggle/working/submission.csv'
    _an_p_wa = '/kaggle/working/analog_cands.json'
    _sub_wa = _w_pd.read_csv(_sub_p_wa, dtype=str, keep_default_na=False)

    _drz_wa = globals().get('_V132_DRFP_Z') or {{}}
    _fb_wa = globals().get('_V132_FP_BITS')
    _S_wa = globals().get('_V136_CELL36_STATE') or {{}}
    _LM_wa = _S_wa.get('lib_max') or {{}}
    _weak_fn_wa = globals().get('_weak_group')
    _weak_set_wa = _weak_fn_wa('/kaggle/working') if callable(_weak_fn_wa) else set()
    _gdir_wa = _w_Path('/kaggle/input/{PRIVATE_V138_DS}')
    if not _gdir_wa.exists():
        _gdir_wa = _w_Path('/kaggle/input/datasets/{PRIVATE_V138_DS}')
    _tpq_wa = _w_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    if not _tpq_wa.exists():
        _tpq_wa = _w_Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    assert _drz_wa and _fb_wa is not None and _w_o.path.isfile(_an_p_wa), 'Missing _V132_DRFP_Z or analog_cands.json!'

    if str(_gdir_wa) not in _w_sys.path:
        _w_sys.path.insert(0, str(_gdir_wa))
    from route2.v83_pool_fusion import compute_fpnet_bits as _wa_cfb
    import c2ms_cell47_helper_v5 as _wa_c2h

    _A_wa = _w_j.load(open(_an_p_wa, encoding='utf-8'))
    _dir_tau_eff = {direct_tau:.3f} if _is_rr_wa else 2.0
    _lib_g_eff = {lib_guard:.3f} if _is_rr_wa else 2.0

    # Pass 1 (0s GPU): find weak molecules passing direct/lib/lgb guards whose Top-30 analogs have ANY candidate with z_vs_max25 >= 0.10!
    _prefilt = {{}}
    _cands_c2_wa = {{}}
    _n_weak_checked = 0
    for _mid, _raw in zip(_sub_wa['molecule_id'].astype(str), _sub_wa['smiles']):
        if _is_rr_wa and (_mid not in _weak_set_wa):
            continue
        _a = _A_wa.get(_mid)
        if not _a or not _a.get('cands'):
            continue
        if float(_a.get('direct', 0.0)) >= _dir_tau_eff or float(_LM_wa.get(_mid, 0.0)) >= _lib_g_eff:
            continue
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 2:
            continue
        _zm = _drz_wa.get(_mid)
        if _zm is None:
            continue
        _items = sorted(_a['cands'].items(), key=lambda kv: -float(kv[1]))[:30]
        if not _items or float(_items[0][1]) < {lgb_min:.3f}:
            continue
        _n_weak_checked += 1
        _smap = _a.get('smiles') or {{}}

        # Compute Top-25 pool DreamsFP max25 & std!
        _pscs = []
        for _ps in _L:
            _fv = _wa_cfb(_ps, _fb_wa)
            if _fv is not None:
                _pscs.append(float(_fv @ _zm))
        if len(_pscs) < 2:
            continue
        _max25 = float(max(_pscs))
        _sd25 = float(_w_np.std(_pscs))
        if not (_w_m.isfinite(_sd25) and _sd25 > 1e-6):
            continue

        _smis_a = []
        _iks_a = []
        _lgbs_a = []
        _drs_a = []
        _any_near = False
        for _k, _lv in _items:
            _asmi = _smap.get(_k)
            if not _asmi or ';' in str(_asmi):
                continue
            _fv = _wa_cfb(str(_asmi), _fb_wa)
            _dsc = float(_fv @ _zm) if _fv is not None else _w_np.nan
            if _w_m.isfinite(_dsc) and (_dsc - _max25) / _sd25 >= ({z_thr:.3f} - 0.15):
                _any_near = True
            _smis_a.append(str(_asmi))
            _iks_a.append(str(_k)[:14])
            _lgbs_a.append(float(_lv))
            _drs_a.append(_dsc)
        if _any_near and len(_smis_a) >= 1:
            _prefilt[_mid] = (_smis_a, _iks_a, _w_np.asarray(_lgbs_a, dtype=_w_np.float64), _w_np.asarray(_drs_a, dtype=_w_np.float64), _max25, _sd25)
            if len(_smis_a) >= 2:
                _cands_c2_wa[_mid] = _smis_a

    # Pass 2: batch-score C2MS-v6 DualPol ONLY on prefiltered weak candidates (~10-20s GPU on hidden test!)
    _c2_wa_res = {{}}
    if _cands_c2_wa:
        _dev_wa = _w_torch.device('cuda:0' if _w_torch.cuda.is_available() else 'cpu')
        _c2_wa_res, _, _ = _wa_c2h.score_dual_polarity_c2ms(
            _tpq_wa, _cands_c2_wa,
            _gdir_wa / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt',
            c2ms_neg_ckpt=_gdir_wa / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt',
            device=_dev_wa, batch_size=128,
        )
        if _w_torch.cuda.is_available():
            _w_torch.cuda.empty_cache()

    def _wa_zs(_arr):
        _ok = _w_np.isfinite(_arr)
        if int(_ok.sum()) < 2:
            return None
        _sd = float(_arr[_ok].std())
        if _sd <= 1e-9:
            return None
        _o = _w_np.full_like(_arr, -5.0)
        _o[_ok] = (_arr[_ok] - float(_arr[_ok].mean())) / _sd
        return _o

    _new_col_wa = []
    _n_fired = _n_already_r12 = _n_r1_changed = 0
    for _mid, _raw in zip(_sub_wa['molecule_id'].astype(str), _sub_wa['smiles']):
        if _mid not in _prefilt:
            _new_col_wa.append(_raw); continue
        _smis_a, _iks_a, _lgbs_a, _drs_a, _max25, _sd25 = _prefilt[_mid]
        _c2_m = _c2_wa_res.get(_mid) or {{}}
        _c2v = _w_np.array([float(_c2_m.get(s, _w_np.nan)) for s in _smis_a], dtype=_w_np.float64)
        if len(_smis_a) == 1:
            _bi = 0
        else:
            _zl = _wa_zs(_lgbs_a)
            _zd = _wa_zs(_drs_a)
            _zc = _wa_zs(_c2v)
            _comb = ({w_lgb:.3f} * _zl if _zl is not None else 0.0)
            if _zd is not None: _comb = _comb + {w_dr:.3f} * _zd
            if _zc is not None: _comb = _comb + {w_c2:.3f} * _zc
            _bi = int(_w_np.argmax(_comb)) if isinstance(_comb, _w_np.ndarray) else 0
        _best_smi = _smis_a[_bi]
        _best_ik = _iks_a[_bi]
        _best_dr = float(_drs_a[_bi])
        if not (_w_m.isfinite(_best_dr) and (_best_dr - _max25) / _sd25 >= {z_thr:.3f}):
            _new_col_wa.append(_raw); continue
        _bm = _w_Chem.MolFromSmiles(_best_smi)
        if _bm is None:
            _new_col_wa.append(_raw); continue
        _best_ik_real = _w_IK(_bm)[:14]

        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        _iks_L = []
        for _s in _L:
            _m = _w_Chem.MolFromSmiles(_s)
            _iks_L.append(_w_IK(_m)[:14] if _m is not None else '')
        # Never touch Rank 1; skip if already Rank 1 or Rank 2!
        if _best_ik_real in set(_iks_L[:2]):
            _n_already_r12 += 1
            _new_col_wa.append(_raw); continue

        _out_L = [_L[0], _best_smi]
        _seen_k = {{k for k in (_iks_L[0], _best_ik_real) if k}}
        for _s, _k in zip(_L[1:], _iks_L[1:]):
            if (not _k) or (_k not in _seen_k):
                _out_L.append(_s)
                if _k: _seen_k.add(_k)
            if len(_out_L) >= 25:
                break
        _out_L = _out_L[:25]
        assert _out_L[0] == _L[0], 'Weak AN2-DR+C2 Rank-1 lock violation!'
        _n_fired += 1
        _new_col_wa.append(';'.join(_out_L))

    if _is_rr_wa and _n_fired > 0:
        _res_wa = _sub_wa.assign(smiles=_new_col_wa)
        assert len(_res_wa) == len(_sub_wa)
        _res_wa.to_csv(_sub_p_wa + '.wa_tmp', index=False)
        _w_o.replace(_sub_p_wa + '.wa_tmp', _sub_p_wa)

    print('[{audit_tag}]', _w_j.dumps(dict(
        tag='{audit_tag}', is_rerun=_is_rr_wa, applied=bool(_is_rr_wa and _n_fired > 0),
        weak_checked=_n_weak_checked, prefilt=len(_prefilt), c2_scored=len(_c2_wa_res),
        fired=_n_fired, already_r12=_n_already_r12, r1_changed=_n_r1_changed,
        lgb_min={lgb_min:.2f}, z_thr={z_thr:.2f}, weights=[{w_lgb:.2f}, {w_dr:.2f}, {w_c2:.2f}],
        seconds=round(_w_t.time() - _t0_wa, 2),
    )), flush=True)
except Exception as _wa_exc:
    import traceback as _wa_tb
    _wa_tb.print_exc()
    if not (bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
    print('[{audit_tag}] ERROR skipped safely:', _wa_exc, flush=True)
"""
    ast.parse(code)
    return code


def build_v142b_cell41_max25_expe(
    z_thr_weak: float = 0.25,
    z_thr_nonweak: float = 0.00,
    lib_guard: float = 0.80,
    budget_s: float = 600.0,
    audit_tag: str = "FINAL-AUDIT-V142B-MAX25-EXPE",
) -> str:
    """Self-contained Cell 41: `Max25`-Gated `0s`-GPU *De Novo* `EXP E` Positional Regioisomer Cascade!"""
    eng_src = _extract_pure_rdkit_edit_engine()
    ast.parse(eng_src)
    z_eng = base64.b64encode(zlib.compress(eng_src.encode("utf-8"), 9)).decode("ascii")

    code = f"""# ===== Cell 41: v142b Max25-Gated 0s-GPU De Novo EXP E Positional Regioisomer Cascade =====
# Non-circular C2-ranked valNP150 proof (ref = max(sc_Top25)):
#   - Weak (@R3, lock R1..R2, z>=+0.25): 20.8:1 ratio (5.2x safer than ref=r1!), M80=+0.0046, M75=+0.0062 (3/3 folds!)
#   - NonWeak (@R5, lock R1..R4, z>=+0.00): 46.9:1 ratio (4.5x safer than ref=r1!), M80=+0.0057, M75=+0.0073 (3/3 folds!)
try:
    import base64 as _e_b64, json as _e_j, math as _e_m, os as _e_o, sys as _e_sys, time as _e_t, zlib as _e_zl
    from pathlib import Path as _e_Path
    import numpy as _e_np, pandas as _e_pd
    from rdkit import Chem as _e_Chem, RDLogger as _e_RL
    from rdkit.Chem.inchi import MolToInchiKey as _e_IK
    _e_RL.DisableLog('rdApp.*')

    _t0_ex = _e_t.time()
    _is_rr_ex = bool(_e_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _nb_t0_ex = globals().get('T0', None)
    _left_ex = (8.70 * 3600.0 - (_e_t.time() - float(_nb_t0_ex))) if isinstance(_nb_t0_ex, (int, float)) else 3600.0
    _bgt_ex = min({budget_s:.1f}, max(30.0, _left_ex - 120.0)) if _is_rr_ex else 45.0

    _sub_p_ex = '/kaggle/working/submission.csv'
    _sub_ex = _e_pd.read_csv(_sub_p_ex, dtype=str, keep_default_na=False)
    _S_ex = globals().get('_V136_CELL36_STATE') or {{}}
    _LM_ex = _S_ex.get('lib_max') or {{}}
    _drz_ex = globals().get('_V132_DRFP_Z') or {{}}
    _fb_ex = globals().get('_V132_FP_BITS')
    assert _drz_ex and _fb_ex is not None, 'Missing cached _V132_DRFP_Z / _V132_FP_BITS for Max25 EXP E!'

    _mod_p_ex = _e_Path('/kaggle/working/_expe_regio_v142.py')
    _mod_p_ex.write_text(_e_zl.decompress(_e_b64.b64decode('{z_eng}')).decode('utf-8'), encoding='utf-8')
    if '/kaggle/working' not in _e_sys.path:
        _e_sys.path.insert(0, '/kaggle/working')
    import _expe_regio_v142 as _ex_eng
    from route2.v83_pool_fusion import compute_fpnet_bits as _ex_cfb

    _weak_fn = globals().get('_weak_group')
    _weak_set = _weak_fn('/kaggle/working') if callable(_weak_fn) else set()

    _lib_g_eff = {lib_guard:.3f} if _is_rr_ex else 2.0
    _new_col_ex = []
    _n_checked = _n_gen_mols = _n_fired_w = _n_fired_nw = _n_ins_tot = 0
    _r1_changed = 0
    _limit_n = len(_sub_ex) if _is_rr_ex else 12

    for _idx_ex, (_mid, _raw) in enumerate(zip(_sub_ex['molecule_id'].astype(str), _sub_ex['smiles'])):
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if _idx_ex >= _limit_n or len(_L) < 3 or (_e_t.time() - _t0_ex) > _bgt_ex:
            _new_col_ex.append(_raw); continue
        if float(_LM_ex.get(_mid, 0.0)) >= _lib_g_eff:
            _new_col_ex.append(_raw); continue
        _zm = _drz_ex.get(_mid)
        if _zm is None:
            _new_col_ex.append(_raw); continue

        _n_checked += 1
        _iks_L = []
        _scs_L = []
        for _s in _L:
            _m = _e_Chem.MolFromSmiles(_s)
            _iks_L.append(_e_IK(_m)[:14] if _m is not None else '')
            _fv = _ex_cfb(_s, _fb_ex)
            _scs_L.append(float(_fv @ _zm) if _fv is not None else _e_np.nan)
        _ok_s = [x for x in _scs_L if _e_m.isfinite(x)]
        if len(_ok_s) < 2:
            _new_col_ex.append(_raw); continue
        _sd_L = float(_e_np.std(_ok_s))
        if not (_e_m.isfinite(_sd_L) and _sd_L > 1e-6):
            _new_col_ex.append(_raw); continue
        _ref_sc = float(max(_ok_s))  # MAX25 gate!
        _excl = set(k for k in _iks_L if k)

        _regio = _ex_eng.enum_regio_exact(_L[:3], _excl, max_per_scaf=40, max_total=100)
        if not _regio:
            _new_col_ex.append(_raw); continue
        _n_gen_mols += 1

        _is_w = (_mid in _weak_set)
        _z_thr = {z_thr_weak:.3f} if _is_w else {z_thr_nonweak:.3f}
        _start_r = 3 if _is_w else 5   # lock R1..R2 on weak (preserving R1 + AN2-DR+C2 R2!), lock R1..R4 on nonweak!
        _k_ins = 4

        _scored_ex = []
        for _k, _cs in _regio.items():
            _fv = _ex_cfb(_cs, _fb_ex)
            if _fv is not None:
                _sc = float(_fv @ _zm)
                if (_sc - _ref_sc) / _sd_L >= _z_thr:
                    _scored_ex.append((_sc, _k, _cs))
        if not _scored_ex:
            _new_col_ex.append(_raw); continue
        _scored_ex.sort(key=lambda t: -t[0])

        _p = min(_start_r - 1, len(_L))
        _out_L = list(_L[:_p])
        _seen_k = set(k for k in _iks_L[:_p] if k)
        _added = 0
        for _, _k, _cs in _scored_ex:
            if _k not in _seen_k:
                _out_L.append(_cs); _seen_k.add(_k); _added += 1
                if _added >= _k_ins:
                    break
        for _s, _k in zip(_L[_p:], _iks_L[_p:]):
            if (not _k) or (_k not in _seen_k):
                _out_L.append(_s)
                if _k: _seen_k.add(_k)
            if len(_out_L) >= 25:
                break
        _out_L = _out_L[:25]
        assert _out_L[0] == _L[0] and _out_L[:_p] == _L[:_p], 'Max25 EXP E lock violation!'
        if _added > 0:
            if _is_w: _n_fired_w += 1
            else: _n_fired_nw += 1
            _n_ins_tot += _added
            _new_col_ex.append(';'.join(_out_L))
        else:
            _new_col_ex.append(_raw)

    if _is_rr_ex and (_n_fired_w + _n_fired_nw) > 0:
        _res_ex = _sub_ex.assign(smiles=_new_col_ex)
        assert len(_res_ex) == len(_sub_ex)
        _res_ex.to_csv(_sub_p_ex + '.expe_tmp', index=False)
        _e_o.replace(_sub_p_ex + '.expe_tmp', _sub_p_ex)

    print('[{audit_tag}]', _e_j.dumps(dict(
        tag='{audit_tag}', ref='max25', is_rerun=_is_rr_ex,
        applied=bool(_is_rr_ex and (_n_fired_w + _n_fired_nw) > 0),
        checked=_n_checked, gen_mols=_n_gen_mols,
        fired_weak=_n_fired_w, fired_nonweak=_n_fired_nw, ins_tot=_n_ins_tot,
        r1_changed=_r1_changed, z_weak={z_thr_weak:.2f}, z_nonweak={z_thr_nonweak:.2f},
        seconds=round(_e_t.time() - _t0_ex, 2),
    )), flush=True)
except Exception as _ex_err:
    import traceback as _ex_tb
    _ex_tb.print_exc()
    if not (bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
    print('[{audit_tag}] ERROR skipped safely:', _ex_err, flush=True)
"""
    ast.parse(code)
    return code


def build_variant(
    out_dir: Path,
    slug: str,
    title: str,
    user: str,
    with_tail: bool = False,
    with_expe: bool = False,
) -> Path:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    src_meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb.get("metadata", {}).pop("kaggle", None)

    vlabel = ("v142b" if with_expe else "v142a") + ("_tail" if with_tail else "")
    nb["cells"][0]["source"] = (
        f"# CASMI 2026 · Team Molecool bois (`{vlabel}`) — `VT-DECA` + `AN2-DR+C2` + Post-STRAT `Weak Max25 AN2 @R2` + Pre-STRAT `GL-v5+ICE-v3` + `DECA-10P`"
        + (" + `Max25 De Novo EXP E`" if with_expe else "")
        + (" + `R1Lock Tail Union`" if with_tail else "")
        + f"\n\n100% Enveda Host Compliant (2026-12-06 Rule: ZERO NIST / ZERO CASMI / ZERO proprietary data; `{PRIVATE_V138_DS}`, `ms=0, ds=22, TOT=24`, Cell 17 119-row NIST filter active).\n"
        + "\nCredits: José Pedro Solano, dennis6886, omerfarukmerey, koushikrudra, kozykappa, yunlong, jiyuhao1213, jnliang, Saner Turhaner, n10705013, guiwuer, rishabhbafnaiiitd, panyizhouhahaha, hukumjailer, adityaraj0612, ahmedberatozer, ishankarnick, dmitriigluzdov, taeyangg4, samartalwar, bgunshui, popwenman, alexchilton, Pluskal Lab (DreaMS/MassSpecGym/MSnLib), MassBank, MS-DIAL, GNPS2.\n"
    ).splitlines(keepends=True)

    # Cell 6: Clean Sequential Pre-STRAT FROZEN c41 (GL-v5 + ICE-v3 ONLY; ZERO FPNet-OptA-v2!)
    nb["cells"][6]["source"] = patch_cell6_frozen_prestrat_only("".join(nb["cells"][6]["source"])).splitlines(keepends=True)
    # Cell 17: 119-row NIST compliance hardening
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    # Replace Cell 36 BEFORE inserting Cell 35 (zlib-compressed to keep .ipynb < 1024 KB!)
    c37_code = build_v142_cell37_an2_drc2(w_lgb=0.10, w_dr=1.00, w_c2=1.00)
    z_c37 = base64.b64encode(zlib.compress(c37_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 37: {vlabel} AN2-DR+C2 (0.10*lgb + 1.0*DR + 1.0*C2MS-v6) + DECA-10P Dual-Polarity + 4-Arch FCLC\n"
        "import base64 as _b64, zlib as _zl\n"
        f"exec(compile(_zl.decompress(_b64.b64decode('{z_c37}')).decode('utf-8'), 'cell37_{vlabel}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    # Insert Cell 35: VT-DECA with GPU device='cuda' fix + shared _V132_DRFP_Z!
    c35_code = build_v141_cell35_vt_deca_shared_z()
    nb["cells"].insert(35, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c35_code.splitlines(keepends=True)})

    # Insert Cell 40: Post-STRAT 7/6/5-Arch Swap + 0-NIST ExtLib (AFTER Cell 39 STRAT, BEFORE final summary cell!)
    c40_swap = build_v138_cell39_swap_and_extlib(
        min_margin_7=0.25, min_margin_6=0.30, min_margin_5=0.35, cap=15, lib_guard=0.825,
        audit_tag=f"AUDIT-{vlabel.upper()}-C40-SWAP-EXTLIB",
    )
    nb["cells"].insert(40, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c40_swap.splitlines(keepends=True)})

    # Insert optional Tail Union BEFORE Weak AN2-DR+C2 & Max25 EXP E so Tail Union never displaces Rank 2 AN2 / Rank 3-6 EXP E!
    insert_pos = 41
    if with_tail:
        c_tail = build_v138b_cell40_dreams_r1lock_tail(
            rrf_w=0.35, audit_tag=f"AUDIT-{vlabel.upper()}-TAIL-UNION"
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_tail.splitlines(keepends=True)})
        insert_pos += 1

    # Insert Post-STRAT Max25-Gated Weak AN2-DR+C2 @R2 (R1 100% LOCKED!)
    c40b_code = build_v142_cell40b_weak_an2_drc2(
        w_lgb=0.10, w_dr=1.00, w_c2=1.00, lgb_min=-1.5, z_thr=0.25,
        audit_tag=f"FINAL-AUDIT-{vlabel.upper()}-WEAK-AN2-DRC2",
    )
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c40b_code.splitlines(keepends=True)})
    insert_pos += 1

    if with_expe:
        c41_code = build_v142b_cell41_max25_expe(
            z_thr_weak=0.25, z_thr_nonweak=0.00, budget_s=600.0,
            audit_tag=f"FINAL-AUDIT-{vlabel.upper()}-MAX25-EXPE",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c41_code.splitlines(keepends=True)})

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    drop_ds = {"jnliang/casmi26-scorer-v9-fwdfrag", "jnliang/casmi26-scorer-v7-crossphys", "jnliang/casmi26-scorer-v7-xinst", "sanpier/catalogue-experiment-saner"}
    ds = [d for d in src_meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V138_DS):
        if add_d not in ds:
            ds.append(add_d)
    assert len(ds) <= 22 and not any("extlib2" in d.lower() or "fpnet-v2" in d.lower() for d in ds)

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
    assert sz_kb < 1024.0, f"Notebook too big: {sz_kb:.1f} KB"
    assert tot <= 25 and "kaggle" not in nb.get("metadata", {})
    n_code = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            s = "".join(cell["source"])
            if s.strip() and not s.lstrip().startswith(("!", "%")):
                ast.parse(s)
                n_code += 1
    print(f"BUILT OK [{vlabel:10s}]: {out_dir.name} | {meta['id']} | cells={len(nb['cells'])} ({n_code} code, 0 AST) | {sz_kb:.1f}KB | ms=0 ds={len(ds)} tot={tot}")
    return nb_path


def main():
    build_variant(
        SCR / "jh_push_v142a_an2drc2_ms0",
        "casmi26-v142a-an2drc2-ms0",
        "CASMI26 v142a AN2DRC2 ms0",
        "johnnyhyland",
        with_tail=False,
        with_expe=False,
    )
    build_variant(
        SCR / "jh_push_v142b_drc2_expe_ms0",
        "casmi26-v142b-drc2-expe-ms0",
        "CASMI26 v142b DRC2 EXPE ms0",
        "johnnyhyland",
        with_tail=False,
        with_expe=True,
    )
    build_variant(
        SCR / "tj_push_v142a_an2drc2_ms0",
        "casmi26-v142a-an2drc2-ms0",
        "CASMI26 v142a AN2DRC2 ms0",
        "thomasjones98",
        with_tail=False,
        with_expe=False,
    )
    build_variant(
        SCR / "tj_push_v142b_drc2_expe_ms0",
        "casmi26-v142b-drc2-expe-ms0",
        "CASMI26 v142b DRC2 EXPE ms0",
        "thomasjones98",
        with_tail=False,
        with_expe=True,
    )
    build_variant(
        SCR / "tj_push_v142a_an2drc2_tail_ms0",
        "casmi26-v142a-an2drc2-tail-ms0",
        "CASMI26 v142a AN2DRC2 Tail ms0",
        "thomasjones98",
        with_tail=True,
        with_expe=False,
    )
    build_variant(
        SCR / "tj_push_v142b_drc2_expe_tail_ms0",
        "casmi26-v142b-drc2-expe-tail-ms0",
        "CASMI26 v142b DRC2 EXPE Tail ms0",
        "thomasjones98",
        with_tail=True,
        with_expe=True,
    )


if __name__ == "__main__":
    main()
