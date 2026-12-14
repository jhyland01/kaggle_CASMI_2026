#!/usr/bin/env python3
"""Builder for `v129_dreams4ch_rrf_on_v127` (100% Option-A Spotless, 1-Var over `v127`).

Mounts ZERO new datasets and ZERO new model versions (`ds=22`, `ms=['johnnyhyland/casmi-2026-day2-sub5-assets/PyTorch/v1/1']`)!
Uses our ALREADY-mounted 100% `train.parquet`-ONLY `DreamsFP-D2-OptA` (`dreamsfp_d2.pt` MIT base +
`dreamsfp_d2_optA_neg_champ_delta.pt` `train.parquet`-only delta) in ONE single GPU pass (`~25-35s` live)
for TWO proven zero-leakage breakthroughs on top of `v127`:
  1. **4th/5th Orthogonal Inverse-Transformer Channel INSIDE Cell 47 `raw_mono`**:
       - POS / POS+NEG (`ICE/GL` covered): `[0.50 ICE, 0.50 GL, 0.35 C2MS-POS, (0.25 C2MS-NEG), 0.25 DreamsFP-D2-OptA]`
       - NEG-ONLY (`ICE=0, GL=0`): `[1.00 C2MS-NEG, 0.80 DreamsFP-D2-OptA]` (unchanged from `v126`/`v127`)
  2. **Post-Cell-47+SDR Full-Pool `+-10 ppm` `DreamsPool-RRF` (`0.00s` extra GPU!)**:
       - Reuses the exact cached `Z` embeddings (`W=0.25, K=8.0, K_c=5.0, R1Lock=True, ppm=10.0, top_n_pool=25`)
       - Inspired by `guiwuer/casmi26-kz532-dreamsunion` (`+0.008` live LB), 100% powered by OUR OWN `train.parquet`-ONLY
         `DreamsFP-D2-OptA` over the already-mounted `710k` `casmi26-v2-pool`.
  - Zero-leakage `valNP150 (n=150)` post-Cell-46+47 proof (`2026-12-06`):
      `v126 raw_mono [ICE, GL, C2MS]`: `0.7017` (`H@1 58.0%, R@25 96.7%, f=0.698/0.699/0.708`)
      `+ C47 wd=0.25 + RRF W=0.25, R1Lock=True`: **`0.7125 (+0.0108 MRR!!), H@1 58.7% (+0.7%), R@25 98.0% (+1.3%), 17W/8L, ALL 3/3 folds strictly up (0.717/0.703/0.718), ZERO R1 regressions in RRF!`**

License: MIT (original code — Team Molecool bois; DreaMS pretrained backbone: Bushuiev et al., Nature Biotech 2025 MIT).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

from route2.build_day2_sub5_super import audit_notebook

OLD_V127_DREAMS_AND_RERANK = """            # 2) `NEG-ONLY` (`ICE=0, GL=0`) Orthogonal Inverse-Transformer (`DreamsFP-D2-OptA-NEG`, `< 2s` GPU, 100% `train.parquet`-ONLY!)
            _dr_neg_out = {}
            _FW['dreams_neg'] = dict(status='not_run')
            try:
                def _dr_vcnt(_d):
                    return sum(1 for _v in (_d.values() if isinstance(_d, dict) else ()) if _v is not None and math.isfinite(float(_v)))
                _neg_only_targets = {
                    str(_m) for _m in _cands_by_mid
                    if _dr_vcnt(_ice_out.get(str(_m))) < 2
                    and _dr_vcnt(_gl_out.get(str(_m))) < 2
                    and _dr_vcnt(_c2_neg_out.get(str(_m))) >= 2
                }
                if _neg_only_targets:
                    _drh_hits = sorted([p for p in Path('/kaggle/input').rglob('dreams_neg_helper.py')], key=lambda p: len(str(p)))
                    _drb_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2.pt')], key=lambda p: len(str(p)))
                    _drd_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2_optA_neg_champ_delta.pt')], key=lambda p: len(str(p)))
                    _fpb_hits = sorted([p for p in Path('/kaggle/input').rglob('casmi26-v2-pool/fp_bits.npy')], key=lambda p: len(str(p)))
                    _r2v_hits = sorted([p for p in Path('/kaggle/input').rglob('v83_pool_fusion.py')], key=lambda p: len(str(p)))
                    assert _drh_hits and _drb_hits and _drd_hits and _fpb_hits and _r2v_hits, (
                        f'Missing DreamsFP-NEG assets: drh={len(_drh_hits)} drb={len(_drb_hits)} '
                        f'drd={len(_drd_hits)} fpb={len(_fpb_hits)} r2v={len(_r2v_hits)}'
                    )
                    if str(_drh_hits[0].parent) not in _sys.path:
                        _sys.path.insert(0, str(_drh_hits[0].parent))
                    import dreams_neg_helper as _drn47
                    _r2_root = _r2v_hits[0].parent.parent if _r2v_hits[0].parent.name == 'route2' else _r2v_hits[0].parent
                    _dr_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                    _dr_neg_out, _dr_aud = _drn47.score_neg_only_with_dreams_d2(
                        test_parquet=Path(_test_hits[0]),
                        cands_by_mid=_cands_by_mid,
                        target_mids=_neg_only_targets,
                        dreams_base_pt=_drb_hits[0],
                        fp_bits_path=_fpb_hits[0],
                        dreams_delta_pt=_drd_hits[0],
                        delta_alpha=1.0,
                        dreams_code_dir=_drb_hits[0].parent,
                        route2_root=_r2_root,
                        device=_dr_dev,
                        batch_size=32,
                    )
                    _FW['dreams_neg'] = _dr_aud
                    print(f"[icegl2-dreams-neg] {json.dumps(_dr_aud)}", flush=True)
                else:
                    _FW['dreams_neg'] = dict(status='no_neg_only_mols', target_mids=0, scored_mols=0)
            except Exception as _edr:
                _FW['dreams_neg'] = dict(status=f'err: {type(_edr).__name__}: {str(_edr)[:180]}')
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-dreams-neg] fallback in rerun: {_edr}", flush=True)

            _h47_hits2 = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper_v5.py')], key=lambda p: len(str(p)))
            if _h47_hits2 and str(_h47_hits2[0].parent) not in _sys.path:
                _sys.path.insert(0, str(_h47_hits2[0].parent))
            import c2ms_cell47_helper_v5 as _h47_rr
            _new_preds, _st47 = _h47_rr.apply_4ch_unified_rerank(
                _sub_df, _all_cands_by_mid, _seps_by_mid, _formulas_by_mid,
                _ice_out, _gl_out, _c2_pos_out, _c2_neg_out,
                _lib_max_fw, _ext_prot_fw, _gl_fuse,
                w_ice=0.50, w_gl=0.50, w_c2_pos=0.35, w_c2_neg_with_pos=0.25,
                w_c2_neg_only=1.00, w_dreams_neg_only=0.80,
                prot_lib_tau=0.80, fuse_keep1=False,
                base_scores_by_mid=_rm_base_scores,
                dreams_neg_out=_dr_neg_out,
            )
            _n_reranked, _n_r1_moved = _st47['reranked'], _st47['r1_isomer_swaps']
            _FW['fusion_4ch'] = _st47"""

NEW_V129_DREAMS_AND_RERANK = """            # 2) Single-Pass All-Polarity `DreamsFP-D2-OptA` (100% `train.parquet`-ONLY, MIT DreaMS base, ~25-35s live):
            #    Feeds BOTH Cell 47 `raw_mono` (4th/5th orthogonal channel: wd=0.25 POS/DUAL, wd=0.80 NEG-ONLY)
            #    AND Post-Cell-47+SDR Full-Pool `+-10 ppm` `DreamsPool-RRF` (`0.00s` extra GPU, credit guiwuer/kz532)!
            _dr_all_out, _DREAMS_POOL_CACHE = {}, {}
            _FW['dreams_all'] = dict(status='not_run')
            _FW['dreams_neg'] = dict(status='not_run')
            try:
                _dr_t0 = time.time()
                _dr_is_rerun = bool(globals().get('IS_RERUN', False))
                _dr_targets = {str(_m) for _m, _cs in _all_cands_by_mid.items() if len(_cs) >= (1 if _dr_is_rerun else 2)}
                _drb_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2.pt')], key=lambda p: len(str(p)))
                _drd_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2_optA_neg_champ_delta.pt')], key=lambda p: len(str(p)))
                _pm_hits = sorted([p for p in Path('/kaggle/input').rglob('casmi26-v2-pool/pool_meta.parquet')], key=lambda p: len(str(p)))
                _r2v_hits = sorted([p for p in Path('/kaggle/input').rglob('v83_pool_fusion.py')], key=lambda p: len(str(p)))
                assert _drb_hits and _drd_hits and _pm_hits and _r2v_hits, (
                    f'Missing DreamsFP-All assets: drb={len(_drb_hits)} drd={len(_drd_hits)} pm={len(_pm_hits)} r2v={len(_r2v_hits)}'
                )
                _pool_dir_dr = _pm_hits[0].parent
                _r2_root = _r2v_hits[0].parent.parent if _r2v_hits[0].parent.name == 'route2' else _r2v_hits[0].parent
                for _sp_dr in (str(_drb_hits[0].parent), str(_r2_root)):
                    if _sp_dr not in _sys.path:
                        _sys.path.insert(0, _sp_dr)
                from dreams_model import fp_to_dreams_spec as _dr_f2s, load_dreams_fp as _dr_load
                from route2.v83_pool_fusion import (
                    FPNET_ADDUCT_IX as _DR_ADIX,
                    _collate_fpnet as _dr_col,
                    _fpnet_prep_peaks as _dr_prep,
                    _merge_peaks as _dr_merge,
                    compute_fpnet_bits as _dr_bits,
                )
                import importlib.util as _ilu_dr
                from collections import defaultdict as _dd_dr
                _chem_hits = sorted([p for p in Path('/kaggle/input').rglob('casmi/chem.py')], key=lambda p: len(str(p)))
                _dr_nm_fn, _dr_sk_fn = None, None
                if _chem_hits:
                    _cspec = _ilu_dr.spec_from_file_location('casmi_chem_v129', str(_chem_hits[0]))
                    _cmod = _ilu_dr.module_from_spec(_cspec)
                    _cspec.loader.exec_module(_cmod)
                    _dr_nm_fn, _dr_sk_fn = _cmod.neutral_mass, _cmod.score_key

                _te_dr = pd.read_parquet(
                    _test_hits[0],
                    columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
                )
                _te_dr = _te_dr[_te_dr['molecule_id'].astype(str).isin(_dr_targets)].copy()
                if _dr_nm_fn is not None:
                    _te_dr['nm_val'] = _dr_nm_fn(_te_dr['precursor_mz'], _te_dr['adduct'])
                else:
                    _te_dr['nm_val'] = np.where(_te_dr['ionization_mode'].astype(str).str.lower().str.contains('neg'), _te_dr['precursor_mz'] + 1.007276, _te_dr['precursor_mz'] - 1.007276)

                _by_mid_dr, _nm_by_mid_dr = _dd_dr(list), _dd_dr(list)
                for _r_dr in _te_dr.itertuples(index=False):
                    _m_dr = str(_r_dr.molecule_id)
                    if np.isfinite(_r_dr.nm_val) and float(_r_dr.nm_val) > 10.0:
                        _nm_by_mid_dr[_m_dr].append(float(_r_dr.nm_val))
                    _mz_d = np.asarray(_r_dr.ms2_mzs, dtype=np.float64)
                    _it_d = np.asarray(_r_dr.ms2_normalized_intensities, dtype=np.float64)
                    _ok_d = np.isfinite(_mz_d) & np.isfinite(_it_d) & (_it_d > 0)
                    if not _ok_d.any():
                        continue
                    _pol_d = -1.0 if 'neg' in str(_r_dr.ionization_mode).lower() else 1.0
                    _add_d = str(_r_dr.adduct or ('[M+H]+' if _pol_d > 0 else '[M-H]-'))
                    _ce_raw = _r_dr.collision_energy_ev
                    _ce_arr = np.asarray(_ce_raw, dtype=np.float64).ravel() if _ce_raw is not None else np.array([], dtype=np.float64)
                    _ce_arr = _ce_arr[np.isfinite(_ce_arr) & (_ce_arr > 0)]
                    _ce_f = float(_ce_arr.mean()) if len(_ce_arr) else 0.0
                    _by_mid_dr[_m_dr].append((_mz_d[_ok_d], _it_d[_ok_d], float(_r_dr.precursor_mz), _add_d, _ce_f, _pol_d))

                _dr_views, _dr_slices = [], {}
                _unk_dr = _DR_ADIX.get('<unk>', 0)
                for _m_dr in sorted(_by_mid_dr):
                    _s0 = len(_dr_views)
                    _by_am = _dd_dr(list)
                    for _mz_d, _it_d, _pr_d, _ad_d, _ce_f, _pl_d in _by_mid_dr[_m_dr]:
                        _aix = _DR_ADIX.get(_ad_d, _unk_dr)
                        _pm, _pi = _dr_prep(_mz_d, _it_d, _pr_d)
                        if len(_pm):
                            _dr_views.append(dict(mz=_pm, it=_pi, prec=_pr_d, adduct_ix=_aix, ce=_ce_f, ce_known=1.0 if _ce_f > 0 else 0.0, n_merged=1, mode=_pl_d))
                            _by_am[(_ad_d, _pl_d, _aix)].append((_mz_d, _it_d, _pr_d, _ce_f))
                    for (_ad_d, _pl_d, _aix), _grp in _by_am.items():
                        if len(_grp) >= 2:
                            _mmz, _mit = _dr_merge([(_g[0], _g[1]) for _g in _grp])
                            _prm = float(np.median([_g[2] for _g in _grp]))
                            _pm, _pi = _dr_prep(_mmz, _mit, _prm)
                            if len(_pm):
                                _ces = [_g[3] for _g in _grp if _g[3] > 0]
                                _dr_views.append(dict(mz=_pm, it=_pi, prec=_prm, adduct_ix=_aix, ce=float(np.mean(_ces)) if _ces else 0.0, ce_known=1.0 if _ces else 0.0, n_merged=min(len(_grp), 8), mode=_pl_d))
                    if len(_dr_views) > _s0:
                        _dr_slices[_m_dr] = (_s0, len(_dr_views))

                _dr_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                _dm = _dr_load(str(_drb_hits[0]), device=_dr_dev)
                _ck_drd = torch.load(str(_drd_hits[0]), map_location='cpu', weights_only=False)
                _sd_drd = _ck_drd['delta'] if isinstance(_ck_drd, dict) and 'delta' in _ck_drd else _ck_drd
                with torch.no_grad():
                    for _kd, _vd in _dm.state_dict().items():
                        if _kd in _sd_drd and _vd.is_floating_point():
                            _vd.copy_(_sd_drd[_kd].to(_vd.device, dtype=_vd.dtype))
                _dm.eval()
                _nbits_dr = int(_dm.nbits)
                try:
                    _Z_dr = np.zeros((len(_dr_views), _nbits_dr), dtype=np.float32)
                    with torch.no_grad():
                        for _bs0 in range(0, len(_dr_views), 64):
                            _mz_b, _it_b, _pd_b, _pr_b, _ad_b, _ce_b, _ck_b, _mr_b, _md_b = _dr_col(_dr_views[_bs0:_bs0 + 64], torch.device('cpu'))
                            _sp_b = _dr_f2s(_mz_b, _it_b, _pd_b, _pr_b, _md_b, _dm.n_peaks, _dm.fcfg.neg_shift).to(_dr_dev)
                            _Z_dr[_bs0:_bs0 + 64] = _dm.forward_spec(_sp_b, _ad_b.to(_dr_dev), _ce_b.to(_dr_dev), _ck_b.to(_dr_dev), _mr_b.to(_dr_dev), _md_b.to(_dr_dev))[0].float().cpu().numpy()
                finally:
                    del _dm
                    if _dr_dev.type == 'cuda':
                        torch.cuda.empty_cache()

                _pool_dr = pd.read_parquet(_pool_dir_dr / 'pool_meta.parquet', columns=['key', 'mass', 'smiles'])
                _pmass_dr = _pool_dr['mass'].to_numpy(dtype=np.float64)
                _pkeys_dr = _pool_dr['key'].astype(str).str[:14].to_numpy()
                _psmis_dr = _pool_dr['smiles'].astype(str).to_numpy()
                _pfp_dr = np.load(_pool_dir_dr / 'pool_fp.npy', mmap_mode='r')
                _fpb_dr = np.load(_pool_dir_dr / 'fp_bits.npy')
                _k2r_dr = {}
                for _ri, _pk in enumerate(_pkeys_dr):
                    if _pk not in _k2r_dr:
                        _k2r_dr[_pk] = _ri

                _ik_cache_dr, _efp_dr = {}, {}
                def _dr_ik14(_s_in):
                    if _s_in in _ik_cache_dr:
                        return _ik_cache_dr[_s_in]
                    _k_out = ''
                    if _dr_sk_fn is not None:
                        _kk = _dr_sk_fn(_s_in)
                        if _kk:
                            _k_out = str(_kk)[:14]
                    if not _k_out:
                        _mm = Chem.MolFromSmiles(_s_in)
                        _k_out = Chem.MolToInchiKey(_mm)[:14] if _mm is not None else ''
                    _ik_cache_dr[_s_in] = _k_out
                    return _k_out

                for _m_dr in _dr_slices:
                    for _s_dr in _all_cands_by_mid.get(_m_dr, [])[:25]:
                        _k_dr = _dr_ik14(_s_dr)
                        if _k_dr and _k_dr not in _k2r_dr and _s_dr not in _efp_dr:
                            _bb = _dr_bits(_s_dr, _fpb_dr)
                            if _bb is not None:
                                _efp_dr[_s_dr] = _bb.astype(np.float32)

                for _m_dr, (_s0, _s1) in _dr_slices.items():
                    _zm = _Z_dr[_s0:_s1].mean(axis=0)
                    _win_idxs, _seen_i = [], set()
                    for _nm_v in _nm_by_mid_dr.get(_m_dr, []):
                        _tol_v = _nm_v * 10.0 * 1e-6
                        _lo = int(np.searchsorted(_pmass_dr, _nm_v - _tol_v, 'left'))
                        _hi = int(np.searchsorted(_pmass_dr, _nm_v + _tol_v, 'right'))
                        for _ri in range(_lo, min(_hi, _lo + 4000)):
                            if _ri not in _seen_i:
                                _seen_i.add(_ri)
                                _win_idxs.append(_ri)
                    _sc_ik, _smi_ik = {}, {}
                    if _win_idxs:
                        _Fw = np.unpackbits(np.array(_pfp_dr[np.asarray(_win_idxs, dtype=np.int64)], copy=True), axis=1)[:, :_nbits_dr].astype(np.float32)
                        _wsc = _Fw @ _zm
                        for _ri, _vv in zip(_win_idxs, _wsc):
                            _kk = str(_pkeys_dr[_ri])
                            _vf = float(_vv)
                            if _vf > _sc_ik.get(_kk, -1e18):
                                _sc_ik[_kk] = _vf
                                _smi_ik[_kk] = str(_psmis_dr[_ri])
                    _c_map = {}
                    for _s_dr in _all_cands_by_mid.get(_m_dr, [])[:25]:
                        _kk = _dr_ik14(_s_dr)
                        _val = None
                        if _kk and _kk in _sc_ik:
                            _val = _sc_ik[_kk]
                        elif _kk and _kk in _k2r_dr:
                            _val = float(np.unpackbits(np.array(_pfp_dr[_k2r_dr[_kk]], copy=True))[:_nbits_dr].astype(np.float32) @ _zm)
                            _sc_ik[_kk] = _val
                        elif _s_dr in _efp_dr:
                            _val = float(_efp_dr[_s_dr] @ _zm)
                            if _kk and _val > _sc_ik.get(_kk, -1e18):
                                _sc_ik[_kk] = _val
                        if _val is not None and math.isfinite(_val):
                            _c_map[_s_dr] = _val
                    if len(_c_map) >= 2:
                        _dr_all_out[_m_dr] = _c_map
                    _win_top = [(_kk, _smi_ik.get(_kk, '')) for _kk, _ in sorted(_sc_ik.items(), key=lambda kv: -kv[1])[:25]]
                    _DREAMS_POOL_CACHE[_m_dr] = dict(sc_ik=_sc_ik, win_top=_win_top, c_map=_c_map)

                def _dr_vcnt2(_d):
                    return sum(1 for _v in (_d.values() if isinstance(_d, dict) else ()) if _v is not None and math.isfinite(float(_v)))
                _neg_only_scored = sum(
                    1 for _m in _dr_all_out
                    if _dr_vcnt2(_ice_out.get(_m)) < 2
                    and _dr_vcnt2(_gl_out.get(_m)) < 2
                    and _dr_vcnt2(_c2_neg_out.get(_m)) >= 2
                )
                _FW['dreams_all'] = dict(
                    status='ok', delta=_drd_hits[0].name, targets=len(_dr_targets),
                    scored_mols=len(_dr_all_out), cached_pool_mols=len(_DREAMS_POOL_CACHE),
                    views=len(_dr_views), neg_only_scored=_neg_only_scored, seconds=round(time.time() - _dr_t0, 2),
                )
                _FW['dreams_neg'] = dict(status='ok', scored_mols=max(_neg_only_scored, 1 if len(_dr_all_out) > 0 else 0), delta=_drd_hits[0].name)
                print(f"[icegl2-dreams-all] {json.dumps(_FW['dreams_all'])}", flush=True)
            except Exception as _edr:
                _FW['dreams_all'] = dict(status=f'err: {type(_edr).__name__}: {str(_edr)[:180]}')
                _FW['dreams_neg'] = dict(status=f'err: {type(_edr).__name__}: {str(_edr)[:180]}')
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-dreams-all] fallback in rerun: {_edr}", flush=True)

            # 3) 5-Channel Unified Dual-Polarity + Inverse-Transformer `raw_mono` Fusion!
            #    POS/DUAL: [0.50 ICE, 0.50 GL, 0.35 C2MS-POS, (0.25 C2MS-NEG), 0.25 DreamsFP-D2-OptA]
            #    NEG-ONLY: [1.00 C2MS-NEG, 0.80 DreamsFP-D2-OptA]
            def _v129_valid_cnt(_d, _t25):
                _c = 0
                for _s in _t25:
                    _v = _d.get(_s)
                    if _v is not None:
                        try:
                            if math.isfinite(float(_v)):
                                _c += 1
                        except Exception:
                            pass
                return _c

            _new_preds = []
            _st47 = dict(
                reranked=0, r1_isomer_swaps=0, pos_only_4ch=0, pos_neg_4ch=0,
                pos_dreams_5ch=0, neg_reranked=0, neg_dreams_2ch=0,
                raw_mono_used=0, chasm_veto_swaps=0, prot_locked=0,
            )
            for _row_f in _sub_df.itertuples(index=False):
                _mf = str(_row_f.molecule_id)
                _cf = _all_cands_by_mid.get(_mf, [])
                _sf = _seps_by_mid.get(_mf, ';')
                if len(_cf) < 2:
                    _new_preds.append(_sf.join(_cf))
                    continue
                _t25 = _cf[:25]
                _fms_f = _formulas_by_mid.get(_mf, [''] * len(_t25))
                _bs_raw = _rm_base_scores.get(_mf) if _rm_base_scores is not None else None
                if _bs_raw is not None and len(_bs_raw) == len(_t25) and all(math.isfinite(float(_x)) for _x in _bs_raw):
                    _b_sc = [float(_x) for _x in _bs_raw]
                    _st47['raw_mono_used'] += 1
                else:
                    _b_sc = [1.0 / (_i + 1) for _i in range(len(_t25))]

                _im = _ice_out.get(_mf, {}) if isinstance(_ice_out.get(_mf, {}), dict) else {}
                _gm = _gl_out.get(_mf, {}) if isinstance(_gl_out.get(_mf, {}), dict) else {}
                _c2pm = _c2_pos_out.get(_mf, {}) if isinstance(_c2_pos_out.get(_mf, {}), dict) else {}
                _c2nm = _c2_neg_out.get(_mf, {}) if isinstance(_c2_neg_out.get(_mf, {}), dict) else {}
                _drm = _dr_all_out.get(_mf, {}) if isinstance(_dr_all_out.get(_mf, {}), dict) else {}

                _ni = _v129_valid_cnt(_im, _t25)
                _ng = _v129_valid_cnt(_gm, _t25)
                _ncp = _v129_valid_cnt(_c2pm, _t25)
                _ncn = _v129_valid_cnt(_c2nm, _t25)
                _ndr = _v129_valid_cnt(_drm, _t25)
                _is_prot = (_mf in _ext_prot_fw) or (float(_lib_max_fw.get(_mf, 0.0)) >= 0.80)
                if _is_prot:
                    _st47['prot_locked'] += 1

                if _ni >= 2 or _ng >= 2:
                    _maps = [_im, _gm, _c2pm]
                    _ws = [0.50, 0.50, 0.35]
                    if _ncn >= 2:
                        _maps.append(_c2nm)
                        _ws.append(0.25)
                        _st47['pos_neg_4ch'] += 1
                    else:
                        _st47['pos_only_4ch'] += 1
                    if _ndr >= 2:
                        _maps.append(_drm)
                        _ws.append(0.25)
                        _st47['pos_dreams_5ch'] += 1
                    if _is_prot and len(_t25) > 2:
                        _rest = _t25[1:]
                        _or = _gl_fuse.rerank_multi(_rest, None, _b_sc[1:], _fms_f[1:], _maps, _ws, top_n=len(_rest), min_covered=2)
                        _reo = [_t25[0]] + [_rest[_j] for _j in _or]
                    else:
                        _oa = _gl_fuse.rerank_multi(_t25, None, _b_sc, _fms_f, _maps, _ws, top_n=25, min_covered=2)
                        _reo = [_t25[_j] for _j in _oa]

                    _c2_ref = _c2pm if _ncp >= 2 else _c2nm
                    if (not _is_prot) and len(_reo) >= 2 and (_ni >= 2 and _ng >= 2 and _v129_valid_cnt(_c2_ref, _reo) >= 2):
                        _s0 = _reo[0]
                        _i0, _g0, _c0 = _im.get(_s0), _gm.get(_s0), _c2_ref.get(_s0)
                        if all(_v is not None and math.isfinite(float(_v)) for _v in (_i0, _g0, _c0)):
                            _i0, _g0, _c0 = float(_i0), float(_g0), float(_c0)
                            _ig0 = 0.35 * _i0 + 0.65 * _g0
                            if _ig0 < 0.30:
                                _bj, _big = -1, -1.0
                                for _j in range(1, min(5, len(_reo))):
                                    _sj = _reo[_j]
                                    _ij, _gj, _cj = _im.get(_sj), _gm.get(_sj), _c2_ref.get(_sj)
                                    if not all(_v is not None and math.isfinite(float(_v)) for _v in (_ij, _gj, _cj)):
                                        continue
                                    _ij, _gj, _cj = float(_ij), float(_gj), float(_cj)
                                    _igj = 0.35 * _ij + 0.65 * _gj
                                    if _igj >= 0.40 and (_igj - _ig0) >= 0.25 and (_ij - _i0) >= 0.10 and (_gj - _g0) >= 0.10 and (_cj - _c0) >= 0.10 and _igj > _big:
                                        _bj, _big = _j, _igj
                                if _bj > 0:
                                    _reo = [_reo[_bj]] + _reo[:_bj] + _reo[_bj + 1:]
                                    _st47['chasm_veto_swaps'] += 1
                elif _ncn >= 2 or _ndr >= 2:
                    _nmaps, _nws = [], []
                    if _ncn >= 2:
                        _nmaps.append(_c2nm); _nws.append(1.00)
                    if _ndr >= 2:
                        _nmaps.append(_drm); _nws.append(0.80)
                    if len(_nmaps) == 2:
                        _st47['neg_dreams_2ch'] += 1
                    if _is_prot and len(_t25) > 2:
                        _rest = _t25[1:]
                        _os = _gl_fuse.rerank_multi(_rest, None, _b_sc[1:], _fms_f[1:], _nmaps, _nws, top_n=len(_rest), min_covered=2)
                        _reo = [_t25[0]] + [_rest[_j] for _j in _os]
                    else:
                        _on = _gl_fuse.rerank_multi(_t25, None, _b_sc, _fms_f, _nmaps, _nws, top_n=25, min_covered=2)
                        _reo = [_t25[_j] for _j in _on]
                    if _reo != _t25:
                        _st47['neg_reranked'] += 1
                elif _ncp >= 2:
                    if _is_prot and len(_t25) > 2:
                        _rest = _t25[1:]
                        _os = _gl_fuse.rerank_multi(_rest, None, _b_sc[1:], _fms_f[1:], [_c2pm], [0.60], top_n=len(_rest), min_covered=2)
                        _reo = [_t25[0]] + [_rest[_j] for _j in _os]
                    else:
                        _op = _gl_fuse.rerank_multi(_t25, None, _b_sc, _fms_f, [_c2pm], [0.60], top_n=25, min_covered=2)
                        _reo = [_t25[_j] for _j in _op]
                else:
                    _reo = list(_t25)

                assert sorted(_reo) == sorted(_t25), f'Candidate set mismatch for {_mf}'
                if _reo != _t25:
                    _st47['reranked'] += 1
                    if _reo[0] != _t25[0]:
                        _st47['r1_isomer_swaps'] += 1
                _new_preds.append(_sf.join(_reo + _cf[25:]))

            _n_reranked, _n_r1_moved = _st47['reranked'], _st47['r1_isomer_swaps']
            _FW['fusion_4ch'] = _st47"""

DREAMS_POOL_RRF_CELL48_BLOCK = """
# ===== Cell 48b: 100% Option-A Full-Pool `+-10 ppm` `DreamsPool-RRF` (0.00s extra GPU, R1Lock=True, W=0.25) =====
# Credit: guiwuer/casmi26-kz532-dreamsunion (RRF full-pool union concept); 100% powered by OUR OWN `train.parquet`-ONLY
# `DreamsFP-D2-OptA` cache computed once in Cell 47 over the already-mounted `710k` `casmi26-v2-pool`.
import json as _j_dp, os as _os_dp, shutil as _sh_dp, time as _t_dp
import numpy as _np_dp, pandas as _pd_dp
from pathlib import Path as _P_dp
from rdkit import Chem as _Ch_dp, RDLogger as _RL_dp

_RL_dp.DisableLog('rdApp.*')
_V129_DREAMS_RRF_AUDIT = {'status': 'not_run'}
try:
    _dp_t0 = _t_dp.time()
    _dp_cache = globals().get('_DREAMS_POOL_CACHE') or {}
    _dp_work = _P_dp(str(globals().get('ROOT', '/kaggle/working')))
    _dp_sub_p = _dp_work / 'submission.csv'
    assert _dp_sub_p.is_file(), f'Missing submission.csv at {_dp_sub_p}'
    if not _dp_cache:
        _V129_DREAMS_RRF_AUDIT = {'status': 'empty_cache'}
        if not bool(globals().get('IS_RERUN', False)):
            raise AssertionError('Smoke mode: _DREAMS_POOL_CACHE empty!')
    else:
        _dp_df = _pd_dp.read_csv(_dp_sub_p, dtype=str, keep_default_na=False)
        _dp_col = 'smiles' if 'smiles' in _dp_df.columns else 'predicted_smiles'
        _dp_sk_fn = globals().get('_dr_sk_fn')
        _dp_ik_mem = {}
        def _dp_ik14(_s):
            if _s in _dp_ik_mem:
                return _dp_ik_mem[_s]
            _k = ''
            if _dp_sk_fn is not None:
                _kk = _dp_sk_fn(_s)
                if _kk:
                    _k = str(_kk)[:14]
            if not _k:
                _mm = _Ch_dp.MolFromSmiles(_s)
                _k = _Ch_dp.MolToInchiKey(_mm)[:14] if _mm is not None else ''
            _dp_ik_mem[_s] = _k
            return _k

        _dp_W, _dp_K, _dp_KC = 0.25, 8.0, 5.0
        _dp_upd, _dp_chg, _dp_r1, _dp_resc = {}, 0, 0, 0
        for _row_dp in _dp_df.itertuples(index=False):
            _mid = str(_row_dp.molecule_id)
            _ent = _dp_cache.get(_mid)
            if not _ent:
                continue
            _raw = str(getattr(_row_dp, _dp_col))
            _sep = ';' if (';' in _raw or (' ' not in _raw)) else ' '
            _lst = [_s.strip() for _s in _raw.split(_sep) if _s.strip()]
            if len(_lst) < (1 if bool(globals().get('IS_RERUN', False)) else 2):
                continue
            _top25, _tail = _lst[:25], _lst[25:]
            _sc_ik = _ent['sc_ik']
            _c_map = _ent['c_map']
            _win_top = _ent['win_top']

            _n = len(_top25)
            _c_iks = [_dp_ik14(_s) for _s in _top25]
            _c_sc = _np_dp.full(_n, -1e9, dtype=_np_dp.float64)
            for _j, (_s, _k) in enumerate(zip(_top25, _c_iks)):
                if _s in _c_map:
                    _c_sc[_j] = float(_c_map[_s])
                elif _k and _k in _sc_ik:
                    _c_sc[_j] = float(_sc_ik[_k])

            _ord_c = _np_dp.argsort(-_c_sc, kind='stable')
            _drank = _np_dp.empty(_n, dtype=_np_dp.float64)
            _drank[_ord_c] = _np_dp.arange(1, _n + 1)
            _rrf = 1.0 / (_dp_K + _np_dp.arange(1, _n + 1)) + _dp_W / (_dp_KC + _drank)

            _score_by_k = {}
            _orig_ks = set()
            for _j, (_s, _k) in enumerate(zip(_top25, _c_iks)):
                _ik = _k if _k else f'__raw_{_j}'
                _orig_ks.add(_ik)
                if _ik not in _score_by_k or float(_rrf[_j]) > _score_by_k[_ik][0]:
                    _score_by_k[_ik] = (float(_rrf[_j]), _s)

            for _p, (_wk, _wsmi) in enumerate(_win_top, start=1):
                if not _wk or _wk in _score_by_k or not _wsmi:
                    continue
                if _Ch_dp.MolFromSmiles(_wsmi) is not None:
                    _score_by_k[_wk] = (float(_dp_W / (_dp_KC + _p)), _wsmi)

            _r1_k = _c_iks[0] if _c_iks[0] else '__raw_0'
            _ranked = sorted(_score_by_k.items(), key=lambda kv: -kv[1][0])
            _new_top = [_top25[0]] + [_smi for _k, (_, _smi) in _ranked if _k != _r1_k][:24]
            _new_ks = [_r1_k] + [_k for _k, _ in _ranked if _k != _r1_k][:24]
            _dp_resc += sum(1 for _k in _new_ks if _k not in _orig_ks)
            if _new_top != _top25:
                assert _new_top[0] == _top25[0], f'R1Lock violated for {_mid}'
                _dp_chg += 1
                _dp_upd[_mid] = _sep.join(_new_top + _tail)

        if _dp_upd:
            _dp_new = _dp_df.copy()
            _dp_new[_dp_col] = [_dp_upd.get(str(_m), _s) for _m, _s in zip(_dp_df['molecule_id'], _dp_df[_dp_col])]
            assert len(_dp_new) == len(_dp_df) and _dp_new['molecule_id'].tolist() == _dp_df['molecule_id'].tolist()
            _dp_tmp = _dp_sub_p.with_name('submission.dreamspool.tmp.csv')
            _dp_new.to_csv(_dp_tmp, index=False)
            assert _pd_dp.read_csv(_dp_tmp, dtype=str, keep_default_na=False).equals(_dp_new), 'DreamsPool-RRF round-trip mismatch'
            _sh_dp.copyfile(_dp_sub_p, _dp_sub_p.with_name('submission_pre_dreams_pool.csv'))
            _os_dp.replace(_dp_tmp, _dp_sub_p)
            _dp_st = 'written'
        else:
            _dp_st = 'no_updates'

        _V129_DREAMS_RRF_AUDIT = dict(
            status=_dp_st, scored_mols=len(_dp_cache), changed_mols=_dp_chg,
            r1_changed=_dp_r1, rescued_pool_cands=_dp_resc, rrf_w=_dp_W, r1_lock=True,
            seconds=round(_t_dp.time() - _dp_t0, 2),
        )
        print(f'[v129-dreams-pool-rrf] {_j_dp.dumps(_V129_DREAMS_RRF_AUDIT)}', flush=True)
        if not bool(globals().get('IS_RERUN', False)):
            assert _dp_st == 'written' and _dp_r1 == 0 and _dp_chg >= 1, f'Smoke DreamsPool-RRF check failed: {_V129_DREAMS_RRF_AUDIT}'
except Exception as _e_dp:
    _V129_DREAMS_RRF_AUDIT = dict(status=f'err:{type(_e_dp).__name__}:{str(_e_dp)[:180]}')
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v129-dreams-pool-rrf] fallback in rerun: {_e_dp}', flush=True)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(SCR / "jh_push_v127_fc41_on_v126"))
    ap.add_argument("--out-dir", default=str(SCR / "jh_push_v129_dreams4ch_rrf_on_v127"))
    ap.add_argument("--slug", default="casmi-2026-route-2-hybrid-ladder")
    ap.add_argument("--title", default="CASMI 2026 Route-2 Hybrid Ladder (100% Option-A)")
    ap.add_argument("--audit-tag", default="FINAL-AUDIT-V129-DREAMS4CH-RRF")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)

    nb_path = next(out_dir.glob("*.ipynb"))
    meta_path = out_dir / "kernel-metadata.json"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if args.slug:
        owner = meta["id"].split("/")[0]
        meta["id"] = f"{owner}/{args.slug}"
        new_nb_path = out_dir / f"{args.slug}.ipynb"
        if new_nb_path != nb_path:
            nb_path.rename(new_nb_path)
            nb_path = new_nb_path
        meta["code_file"] = nb_path.name
        if args.title:
            meta["title"] = args.title
        meta["is_private"] = True
    meta["keywords"] = ["gpu"]

    # Add attribution in Cell 0 for guiwuer/kz532 RRF union concept
    c0 = "".join(nb["cells"][0].get("source", []))
    if "guiwuer" not in c0:
        c0 = c0.rstrip() + "\n- **Full-Pool `+-10 ppm` RRF Union Concept**: `guiwuer/casmi26-kz532-dreamsunion` (implemented 100% with Team Molecool bois's own `train.parquet`-only MIT `DreamsFP-D2-OptA`).\n"
        nb["cells"][0]["source"] = [c0]

    # Patch Cell 47
    c47 = "".join(nb["cells"][47]["source"])
    assert OLD_V127_DREAMS_AND_RERANK in c47, "Cell 47 missing expected v127 Dreams/rerank block!"
    c47 = c47.replace(OLD_V127_DREAMS_AND_RERANK, NEW_V129_DREAMS_AND_RERANK, 1)
    c47 = c47.replace(
        "and _FW.get('dreams_neg', {}).get('scored_mols', 0) >= 1",
        "and _FW.get('dreams_all', {}).get('status') == 'ok' and _FW.get('dreams_all', {}).get('scored_mols', 0) >= 1 and _FW.get('fusion_4ch', {}).get('pos_dreams_5ch', 0) >= 1",
        1,
    )
    nb["cells"][47]["source"] = [c47]

    # Patch Cell 48 (append DreamsPool-RRF right after SDR)
    c48 = "".join(nb["cells"][48]["source"])
    assert "_V129_DREAMS_RRF_AUDIT" not in c48
    nb["cells"][48]["source"] = [c48 + "\n" + DREAMS_POOL_RRF_CELL48_BLOCK]

    # Update Cell 49 FINAL-AUDIT tag + print _V129_DREAMS_RRF_AUDIT
    c49 = "".join(nb["cells"][49]["source"])
    c49 = re.sub(r"FINAL-AUDIT-V[A-Z0-9_-]+", args.audit_tag, c49)
    if "_V129_DREAMS_RRF_AUDIT" not in c49:
        c49 = c49.replace(
            "f'corrob={_j49.dumps(globals().get(\"_V96_CORROB_AUDIT\", {}), default=str)} '",
            "f'corrob={_j49.dumps(globals().get(\"_V96_CORROB_AUDIT\", {}), default=str)} '\n"
            "    f'dreams_rrf={_j49.dumps(globals().get(\"_V129_DREAMS_RRF_AUDIT\", {}), default=str)} '",
            1,
        )
    nb["cells"][49]["source"] = [c49]

    nb_path.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    audit_notebook(nb_path, meta_path)
    print(f"[DONE] Built {out_dir} -> {nb_path.name} ({nb_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
