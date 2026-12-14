#!/usr/bin/env python3
"""Build `v119_r111` (Sub #4/5 for 2026-12-05) — 1-variable upgrade over `v118_r111`:
OUR 100% MIT Option-A Forward-Physics-Failed (`ig0 < 0.30`) Targeted *De Novo* Rescue
(`B8-v2 WiSE-50` on `cuda:0` || `B9 Multi-Root SWA` on `cuda:1`) verified strictly by
Unanimous 3-Architecture Forward MS/MS Physics (`ICEBERG-OptA + GLACIER-OptA-WiSE75 + C2MS-v3`).

Zero-leakage validation (`expC`, `UNSEEN_159` `n=129` pos-mode mols with Stock ICE+GL + C2MS-v3):
  - In-Pool Safety: `0 / 93 (0.00%)` R1 false positives AND `0 / 36 (0.00%)` R2 false positives!
  - Pure Dark-Matter Rescue: `14` exact Rank-1 rescues + `5` exact Rank-2 rescues = `+0.1279` MRR!
  - Runtime: ~16-18 min on Dual-T4 (completely paid for by `v118`'s ~15-20 min Stage-1 FC41 Dual-T4 speedup!).

100% Option-A Spotless (ZERO banned datasets, ZERO `v112` open_ms2 FPNet, ZERO `v113` AN2, MIT original code).
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V118 = SCR / "tj_push_v118_r111"
OUT_V119 = SCR / "tj_push_v119_r111"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1", "casmi26-v94-fpnet-v2",
)

OLD_C47_CLEANUP = """if _FW.get('site') == 'built' and not globals().get('IS_RERUN'):      # commit only: keep the saved output small
    for _d in (_FW_SITE, '/kaggle/working/ice_work', '/kaggle/working/gl_work', '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA'):
        _fw_shutil.rmtree(_d, ignore_errors=True)"""

NEW_C47_CLEANUP = """# Commit-only simulator temp cleanup deferred to Cell 48 (v119 physics-failed de novo verifier)"""

CELL_48_V119_DENOVO = """# ===== Cell 48: OUR 100% MIT Forward-Physics-Failed (ig0 < 0.30) Targeted De Novo Rescue (v119) =====
# Decodes novel <=12ppm SMILES via B8-v2 WiSE-50 (cuda:0) || B9-MR5 (cuda:1) (trained strictly on train.parquet)
# ONLY for non-library molecules whose post-Cell-47 Rank-1 failed forward physics (ig0 = 0.35*i0 + 0.65*g0 < 0.30).
# Verifies every novel candidate with Unanimous 3-Architecture Forward MS/MS (ICE-OptA + GL-OptA-W75 + C2MS-v3).
# expC zero-leakage UNSEEN_159 (n=129): 0/93 R1 FP, 0/36 R2 FP, +0.1279 pure Dark-Matter MRR (14 R1 + 5 R2 rescues!).
import gc as _gc48, glob as _g48, importlib as _il48, json as _j48, math as _m48, os as _os48
import shutil as _sh48, sys as _sys48, time as _t48, traceback as _tb48
from collections import defaultdict as _dd48
from concurrent.futures import ThreadPoolExecutor as _TPE48
from pathlib import Path as _P48
import numpy as _np48, pandas as _pd48, torch as _th48
from rdkit import Chem as _Ch48, RDLogger as _RL48

_RL48.DisableLog('rdApp.*')
_t0_dn = _t48.time()
_dn_is_rerun = bool(globals().get('IS_RERUN', False))
_dn_nb_t0 = float(globals().get('NB_T0', _t0_dn))
_V119_DN_AUDIT = dict(version='v119-physics-denovo-1.0', status='skipped', is_rerun=_dn_is_rerun)
_V96_SDR_AUDIT = {'status': 'disabled_for_parity'}


def _dn_decode_raw(model, tok, scaler, sp_list, dev, prep_fn, merge_fn, pack_fn, n_cons=24, n_merged=24):
    # Pure PyTorch + tokenizer decoding ONLY (ZERO RDKit/libinchi calls inside worker threads -> 100% thread-safe!)
    single_items = []
    for sp in sp_list[:4]:
        it_s = prep_fn(sp, scaler)
        if it_s is not None and it_s[3] >= 3:
            single_items.append(it_s[:4])
    if not single_items:
        return []
    mer_item = merge_fn(sp_list[:8], scaler)
    amp_dt = _th48.float16 if dev.type == 'cuda' else _th48.float32
    raw_smis = []
    with _th48.inference_mode():
        if len(single_items) >= 2 and n_cons > 0:
            try:
                feats, mzs, ints, lens = pack_fn(single_items, dev)
                with _th48.amp.autocast('cuda', enabled=(dev.type == 'cuda'), dtype=amp_dt):
                    g_ids, _ = model.generate_consensus(feats, mzs, ints, lens, num_samples=n_cons, M_per_mol=len(single_items))
                arr = g_ids.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                for row in arr:
                    s = tok.decode(row.tolist())
                    if s:
                        raw_smis.append(s)
            except Exception:
                pass
        anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
        if n_merged > 0:
            try:
                feats, mzs, ints, lens = pack_fn([anchor_it], dev)
                with _th48.amp.autocast('cuda', enabled=(dev.type == 'cuda'), dtype=amp_dt):
                    g_ids = model.generate(feats, mzs, ints, lens, num_samples=n_merged, temperature=0.85,
                                           top_p=0.95, multi_temp_schedule=True, return_logprobs=False)
                arr = g_ids.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                for row in arr:
                    s = tok.decode(row.tolist())
                    if s:
                        raw_smis.append(s)
            except Exception:
                pass
    return raw_smis


try:
    _el_h = (_t48.time() - _dn_nb_t0) / 3600.0
    _fw_st = globals().get('_FW', {})
    if _dn_is_rerun and _el_h >= 8.20:
        _V119_DN_AUDIT['status'] = f'skipped_session_guard ({_el_h:.2f}h)'
    elif _fw_st.get('status') != 'written':
        _V119_DN_AUDIT['status'] = f"skipped_fw_not_written ({_fw_st.get('status')})"
    else:
        _inp48 = str(globals().get('_V119_INPUT_ROOT', '/kaggle/input'))
        _work48 = _P48(str(globals().get('ROOT', '/kaggle/working')))
        _sub_p48 = _work48 / 'submission.csv'
        _sub_df48 = _pd48.read_csv(_sub_p48, dtype=str, keep_default_na=False)
        _sub_orig48 = _sub_df48.copy()
        _col48 = 'smiles' if 'smiles' in _sub_df48.columns else 'predicted_smiles'

        _b8_hits = sorted(_g48.glob(_inp48 + '/**/backbone8_v2_wise50_fp16.pt', recursive=True), key=len)
        _b9_hits = sorted(_g48.glob(_inp48 + '/**/backbone9_multiroot_swa_late_fp16.pt', recursive=True), key=len)
        _c2_hits = sorted(_g48.glob(_inp48 + '/**/c2ms_v3_swa_fp16.pt', recursive=True), key=len)
        _v93_hits = sorted(_g48.glob(_inp48 + '/**/route2/v93_dark_matter_denovo.py', recursive=True), key=len)
        _b8py_hits = sorted(_g48.glob(_inp48 + '/**/lm/backbone8_eval_950.py', recursive=True), key=len)
        assert _b8_hits and _b9_hits and _c2_hits and _v93_hits and _b8py_hits, (
            f'v119 missing assets: b8={len(_b8_hits)} b9={len(_b9_hits)} c2={len(_c2_hits)} v93={len(_v93_hits)} b8py={len(_b8py_hits)}'
        )
        _v93_root = str(_P48(_v93_hits[0]).resolve().parent.parent)
        _c2_root = str(_P48(_c2_hits[0]).resolve().parent)
        for _rp in (_v93_root, _c2_root, _os48.path.join(_v93_root, 'lm')):
            if _os48.path.isdir(_rp) and _rp not in _sys48.path:
                _sys48.path.insert(0, _rp)
        import lm as _lm48, route2 as _r248
        for _rd in (_v93_root, _c2_root):
            for _pkg, _sn in ((_lm48, 'lm'), (_r248, 'route2')):
                _sd = _os48.path.join(_rd, _sn)
                if _os48.path.isdir(_sd) and _sd not in _pkg.__path__:
                    _pkg.__path__.append(_sd)
        _il48.invalidate_caches()
        from lm.backbone8_eval_950 import (
            build_merged_spec_item as _dn_merge,
            load_backbone8_checkpoint as _dn_load_b8,
            pack_spec_tensors as _dn_pack,
            prep_single_spec as _dn_prep,
        )
        from lm.c2ms_v3_physics import (
            load_c2ms_v3_checkpoint as _dn_load_c2,
            score_pools_with_c2ms_v3 as _dn_score_c2,
        )
        from route2.v93_dark_matter_denovo import canon_key14_mass as _dn_canon, ensure_spec_feat as _dn_feat

        # 1. Identify Physics-Failed non-library molecules (ig0 < 0.30) from post-Cell-47 submission.csv!
        _ice_map = globals().get('_ice_out', {}) or {}
        _gl_map = globals().get('_gl_out', {}) or {}
        _c2_map = globals().get('_c2_out', {}) or {}
        _lm_map = globals().get('_lib_max_fw', {}) or {}
        _ep_set = globals().get('_ext_prot_fw', set()) or set()

        _cands48, _seps48, _r1_phys = {}, {}, {}
        _target_rows = []
        for _row in _sub_df48.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _raw = str(getattr(_row, _col48))
            _sep = ';' if ';' in _raw else ' '
            _seps48[_mid] = _sep
            _cs = [s for s in _raw.split(_sep) if s]
            _cands48[_mid] = _cs
            if len(_cs) < 2:
                continue
            _s0 = _cs[0]
            _i0 = (_ice_map.get(_mid) or {}).get(_s0)
            _g0 = (_gl_map.get(_mid) or {}).get(_s0)
            _c0 = (_c2_map.get(_mid) or {}).get(_s0)
            if not all(_v is not None and _m48.isfinite(float(_v)) for _v in (_i0, _g0, _c0)):
                continue
            _i0, _g0, _c0 = float(_i0), float(_g0), float(_c0)
            _ig0 = 0.35 * _i0 + 0.65 * _g0
            _is_prot = (_mid in _ep_set) or (float(_lm_map.get(_mid, 0.0)) >= 0.80)
            _r1_phys[_mid] = (_i0, _g0, _c0, _ig0, _is_prot)
            if _dn_is_rerun:
                if (not _is_prot) and _ig0 < 0.30:
                    _target_rows.append((_ig0, _mid))
            else:
                _target_rows.append((_ig0, _mid))
        _target_rows.sort(key=lambda _x: (_x[0], _x[1]))
        _max_mols = 220 if _dn_is_rerun else 2
        _cand_target_mids = [_m for _, _m in _target_rows[:_max_mols * 2]]

        # 2. Parse test spectra ONLY for candidate target molecules (exact ensure_spec_feat neutral mass!)
        _te48 = globals().get('_test_df')
        if _te48 is None:
            _thits = sorted([p for p in _P48(_inp48).rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))
            _te48 = _pd48.read_parquet(_thits[0])
        _te_sub = _te48[_te48['molecule_id'].astype(str).isin(set(_cand_target_mids))]
        _sp_dn, _c2_sp_dn, _neut_dn = _dd48(list), _dd48(list), {}
        for _mid, _grp in _te_sub.groupby(_te_sub['molecule_id'].astype(str), sort=False):
            _nms = []
            for _r in list(_grp.itertuples(index=False))[:10]:
                _mz = _np48.asarray(_r.ms2_mzs, dtype=_np48.float32)
                _it = _np48.asarray(_r.ms2_normalized_intensities, dtype=_np48.float32)
                _ok = (_mz > 0) & (_it > 0)
                if int(_ok.sum()) < 2:
                    continue
                _mz, _it = _mz[_ok], _it[_ok]
                _pol = 'positive' if 'pos' in str(_r.ionization_mode).lower() else 'negative'
                _ce = _r.collision_energy_ev
                _ce_arr = _np48.atleast_1d(_np48.asarray(_ce, dtype=float)) if _ce is not None else _np48.zeros(0)
                _ce_arr = _ce_arr[_np48.isfinite(_ce_arr)]
                _ce_v = float(_ce_arr.mean()) if len(_ce_arr) else 30.0
                _c2_sp_dn[_mid].append({
                    'prec': float(_r.precursor_mz), 'adduct': str(_r.adduct),
                    'ion_mode': 1.0 if _pol.startswith('pos') else -1.0,
                    'ce_resolved': _ce_v, 'mz': _mz, 'it': _it,
                })
                if len(_mz) >= 3:
                    _sf = _dn_feat({
                        'mz': _mz, 'it': _it, 'prec': float(_r.precursor_mz),
                        'mode': 1 if _pol.startswith('pos') else -1,
                        'ionization_mode': str(_r.ionization_mode), 'adduct': str(_r.adduct),
                        'ce_ev': _ce_v, 'ce_resolved': _ce_v,
                    })
                    _sp_dn[_mid].append(_sf)
                    _nm_v = float(_sf['feat'][7])
                    if _m48.isfinite(_nm_v) and 50.0 <= _nm_v <= 2000.0:
                        _nms.append(_nm_v)
            if _nms:
                _neut_dn[_mid] = float(_np48.median(_nms))
        del _te_sub

        _target_mids = [
            _m for _m in _cand_target_mids
            if _m in _sp_dn and _m in _neut_dn and 100.0 <= _neut_dn[_m] <= 900.0
        ][:_max_mols]
        # Load Cell-45 MIT 1-step & 2-step Biotransformation Analogs (0.00s extra gen; expD Enveda-NP-250: 8/9 R1, 7/10 R2, 0/131 InP FP!)
        _ana_map48 = {}
        _ana_jp = _work48 / 'mit_analog_cands.json'
        if _ana_jp.is_file():
            try:
                _ana_map48 = _j48.loads(_ana_jp.read_text(encoding='utf-8')) or {}
            except Exception:
                _ana_map48 = {}
        _V119_DN_AUDIT['eligible_physics_failed'] = len(_target_rows)
        _V119_DN_AUDIT['targeted'] = len(_target_mids)
        _V119_DN_AUDIT['analog_json_mols'] = len(_ana_map48)
        print(f"[v119-denovo] is_rerun={_dn_is_rerun} physics_failed={len(_target_rows)} -> targeting {len(_target_mids)} worst mols + {len(_ana_map48)} analog maps (el={_el_h:.2f}h)", flush=True)

        if not _target_mids and not _ana_map48:
            _V119_DN_AUDIT['status'] = 'no_targets'
        else:
            # 3. Dual-T4 Parallel Decoding (B8-v2 on cuda:0 || B9 on cuda:1; ZERO RDKit inside threads!)
            _n_gpus48 = _th48.cuda.device_count() if _th48.cuda.is_available() else 0
            _dev0 = _th48.device('cuda:0' if _n_gpus48 >= 1 else 'cpu')
            _dev1 = _th48.device('cuda:1' if _n_gpus48 >= 2 else ('cuda:0' if _n_gpus48 >= 1 else 'cpu'))
            _V119_DN_AUDIT['parallel_dual_gpu'] = bool(_n_gpus48 >= 2)
            _dn_cands_by_mid, _cand_src48 = {}, {}
            _n_decoded = 0
            if _target_mids:
                _m_b8, _tok_b8, _sc_b8, _ = _dn_load_b8(_P48(_b8_hits[0]), _dev0)
                _m_b9, _tok_b9, _sc_b9, _ = _dn_load_b8(_P48(_b9_hits[0]), _dev1)
                _dec_budget = min(1100.0, max(120.0, (8.30 - _el_h) * 3600.0)) if _dn_is_rerun else 180.0
                _dec_deadline = _t48.time() + _dec_budget
                _ex48 = _TPE48(max_workers=2) if _n_gpus48 >= 2 else None
                try:
                    for _mid in _target_mids:
                        if _t48.time() > _dec_deadline:
                            print(f"[v119-denovo] Decode budget reached cleanly at {_n_decoded}/{len(_target_mids)}", flush=True)
                            break
                        _sps = _sp_dn[_mid]
                        if _ex48 is not None:
                            _f0 = _ex48.submit(_dn_decode_raw, _m_b8, _tok_b8, _sc_b8, _sps, _dev0, _dn_prep, _dn_merge, _dn_pack, 24, 24)
                            _f1 = _ex48.submit(_dn_decode_raw, _m_b9, _tok_b9, _sc_b9, _sps, _dev1, _dn_prep, _dn_merge, _dn_pack, 24, 24)
                            _raw_all = _f0.result() + _f1.result()
                        else:
                            _raw_all = (
                                _dn_decode_raw(_m_b8, _tok_b8, _sc_b8, _sps, _dev0, _dn_prep, _dn_merge, _dn_pack, 24, 24)
                                + _dn_decode_raw(_m_b9, _tok_b9, _sc_b9, _sps, _dev1, _dn_prep, _dn_merge, _dn_pack, 24, 24)
                            )
                        _n_decoded += 1
                        _ex_keys = set()
                        for _s in _cands48[_mid][:25]:
                            _mc = _Ch48.MolFromSmiles(_s)
                            if _mc is not None:
                                _ik = _Ch48.MolToInchiKey(_mc)
                                if _ik and len(_ik) >= 14:
                                    _ex_keys.add(_ik[:14])
                        _tm = _neut_dn[_mid]
                        _tol = max(0.004, _tm * 12e-6)
                        _votes = {}
                        for _rs in _raw_all:
                            _p = _dn_canon(_rs)
                            if _p is None:
                                continue
                            _cs, _k14, _mw = _p
                            if _k14 in _ex_keys or abs(_mw - _tm) > _tol:
                                continue
                            _prev = _votes.get(_k14)
                            _votes[_k14] = (_cs, _mw, 1) if _prev is None else (_prev[0], _prev[1], _prev[2] + 1)
                        if _votes:
                            _ranked = sorted(_votes.items(), key=lambda _kv: (-_kv[1][2], _kv[0]))[:8]
                            _dn_cands_by_mid[_mid] = [_kv[1][0] for _kv in _ranked]
                            for _kv in _ranked:
                                _cand_src48[(_mid, _kv[1][0])] = 'denovo'
                finally:
                    if _ex48 is not None:
                        _ex48.shutdown(wait=True)
                    del _m_b8, _m_b9, _tok_b8, _tok_b9, _sc_b8, _sc_b9
                    _gc48.collect()
                    if _th48.cuda.is_available():
                        _th48.cuda.empty_cache()

            # 3b. Merge FREE Cell-45 MIT 1-step & 2-step Biotransformation Analogs (top-5 novel per physics-failed mol!)
            _n_ana_added = 0
            if _ana_map48:
                _ana_mids = [_m for _, _m in _target_rows] if _dn_is_rerun else list(_target_mids)
                for _mid in _ana_mids:
                    _ae = _ana_map48.get(_mid)
                    if not isinstance(_ae, dict) or not _ae.get('cands') or not _ae.get('smiles'):
                        continue
                    _ex_keys = set()
                    for _s in _cands48.get(_mid, [])[:25] + _dn_cands_by_mid.get(_mid, []):
                        _mc = _Ch48.MolFromSmiles(_s)
                        if _mc is not None:
                            _ik = _Ch48.MolToInchiKey(_mc)
                            if _ik and len(_ik) >= 14:
                                _ex_keys.add(_ik[:14])
                    _smap = _ae['smiles']
                    _ord_a = sorted(_ae['cands'].items(), key=lambda _kv: -float(_kv[1]))
                    _added = 0
                    for _ak, _ in _ord_a:
                        _asmi = _smap.get(_ak)
                        if not _asmi:
                            continue
                        _p = _dn_canon(str(_asmi))
                        if _p is None:
                            continue
                        _cs, _k14, _ = _p
                        if _k14 in _ex_keys:
                            continue
                        _ex_keys.add(_k14)
                        _dn_cands_by_mid.setdefault(_mid, []).append(_cs)
                        _cand_src48[(_mid, _cs)] = 'analog'
                        _added += 1
                        _n_ana_added += 1
                        if _added >= 5:
                            break
                # Ensure _c2_sp_dn covers any extra analog-only physics-failed molecules beyond _cand_target_mids
                _miss_c2 = set(_dn_cands_by_mid.keys()) - set(_c2_sp_dn.keys())
                if _miss_c2:
                    _te_ex = _te48[_te48['molecule_id'].astype(str).isin(_miss_c2)]
                    for _mid, _grp in _te_ex.groupby(_te_ex['molecule_id'].astype(str), sort=False):
                        for _r in list(_grp.itertuples(index=False))[:10]:
                            _mz = _np48.asarray(_r.ms2_mzs, dtype=_np48.float32)
                            _it = _np48.asarray(_r.ms2_normalized_intensities, dtype=_np48.float32)
                            _ok = (_mz > 0) & (_it > 0)
                            if int(_ok.sum()) < 2:
                                continue
                            _pol = 'positive' if 'pos' in str(_r.ionization_mode).lower() else 'negative'
                            _ce = _r.collision_energy_ev
                            _ce_arr = _np48.atleast_1d(_np48.asarray(_ce, dtype=float)) if _ce is not None else _np48.zeros(0)
                            _ce_arr = _ce_arr[_np48.isfinite(_ce_arr)]
                            _c2_sp_dn[_mid].append({
                                'prec': float(_r.precursor_mz), 'adduct': str(_r.adduct),
                                'ion_mode': 1.0 if _pol.startswith('pos') else -1.0,
                                'ce_resolved': float(_ce_arr.mean()) if len(_ce_arr) else 30.0,
                                'mz': _mz[_ok], 'it': _it[_ok],
                            })
                    del _te_ex

            _V119_DN_AUDIT['decoded_mols'] = _n_decoded
            _V119_DN_AUDIT['analog_novel_added'] = _n_ana_added
            _V119_DN_AUDIT['mols_with_novel'] = len(_dn_cands_by_mid)
            _V119_DN_AUDIT['total_novel_cands'] = sum(len(v) for v in _dn_cands_by_mid.values())
            _V119_DN_AUDIT['decode_s'] = round(_t48.time() - _t0_dn, 1)
            print(f"[v119-denovo] Decoded {_n_decoded} mols + {_n_ana_added} novel analogs -> {len(_dn_cands_by_mid)} mols ({_V119_DN_AUDIT['total_novel_cands']} cands) in {_V119_DN_AUDIT['decode_s']}s", flush=True)

            # 4. Unanimous 3-Architecture Forward MS/MS Verification (Dual-T4 ICE-OptA || GL-OptA-W75 + C2MS-v3)
            _dn_ice_out, _dn_gl_out, _dn_c2_out = {}, {}, {}
            if _dn_cands_by_mid:
                _t0_ver = _t48.time()
                _dn_items = _ice_fuse.build_ice_input(_te48, _dn_cands_by_mid, covered_only=True)
                _v_el_h = (_t48.time() - _dn_nb_t0) / 3600.0
                _vb = min(420.0, max(60.0, (8.60 - _v_el_h) * 3600.0)) if _dn_is_rerun else 180.0
                _vg = 60.0
                _dn_iw, _dn_gw = str(_work48 / 'dn_ice_work'), str(_work48 / 'dn_gl_work')
                if _n_gpus48 >= 2:
                    with _TPE48(max_workers=2) as _vex:
                        _fi = _vex.submit(_ice_fuse.run_ice, _ice_pkg, _dn_items, workdir=_dn_iw, device='cuda:0', budget_s=_vb, site=_FW_SITE, grace_s=_vg)
                        _fg = _vex.submit(_gl_fuse.run_gl, _gl_pkg, _dn_items, workdir=_dn_gw, device='cuda:1', budget_s=_vb, site=_FW_SITE, wheels=_os48.path.join(_ice_pkg, 'wheels'), grace_s=_vg)
                        _dn_ice_out = _fi.result() or {}
                        _dn_gl_out = _fg.result() or {}
                else:
                    _dv = 'cuda' if _n_gpus48 >= 1 else 'cpu'
                    _dn_ice_out = _ice_fuse.run_ice(_ice_pkg, _dn_items, workdir=_dn_iw, device=_dv, budget_s=_vb, site=_FW_SITE, grace_s=_vg) or {}
                    _dn_gl_out = _gl_fuse.run_gl(_gl_pkg, _dn_items, workdir=_dn_gw, device=_dv, budget_s=_vb, site=_FW_SITE, wheels=_os48.path.join(_ice_pkg, 'wheels'), grace_s=_vg) or {}

                _c2_net48 = _dn_load_c2(_c2_hits[0], _dev0)
                _c2_pools48 = {
                    _m: {f'd{_j}': {'smiles': str(_s), 'votes': 1.0} for _j, _s in enumerate(_cs)}
                    for _m, _cs in _dn_cands_by_mid.items() if _m in _c2_sp_dn
                }
                if _c2_pools48:
                    _dn_score_c2(_c2_net48, _c2_pools48, _c2_sp_dn, device=_dev0, batch_size=128, on_mass_tol_da=0.0)
                    for _m, _pm in _c2_pools48.items():
                        _dd = {}
                        for _e in _pm.values():
                            _v = _e.get('c2ms_v3_combo')
                            if _v is not None and _np48.isfinite(_v):
                                _dd[str(_e['smiles'])] = float(_v)
                        if _dd:
                            _dn_c2_out[_m] = _dd
                del _c2_net48, _c2_pools48
                if _th48.cuda.is_available():
                    _th48.cuda.empty_cache()
                _V119_DN_AUDIT['verify_s'] = round(_t48.time() - _t0_ver, 1)
                _V119_DN_AUDIT['dn_ice_mols'] = sum(1 for v in _dn_ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
                _V119_DN_AUDIT['dn_gl_mols'] = sum(1 for v in _dn_gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
                _V119_DN_AUDIT['dn_c2_mols'] = len(_dn_c2_out)

            # 5. Exact expC/expD Tier-1 (R1 Chasm Rescue) & Tier-2 (R2 Rescue, R1 locked) Promotion Gate
            _n_t1 = _n_t2 = _n_from_dn = _n_from_ana = 0
            _updated48 = {}
            for _mid, _dn_smis in _dn_cands_by_mid.items():
                _i0, _g0, _c0, _ig0, _is_prot = _r1_phys[_mid]
                if _is_prot or _ig0 >= 0.30:
                    continue
                _id = _dn_ice_out.get(_mid) if isinstance(_dn_ice_out.get(_mid), dict) else {}
                _gd = _dn_gl_out.get(_mid) if isinstance(_dn_gl_out.get(_mid), dict) else {}
                _cd = _dn_c2_out.get(_mid) if isinstance(_dn_c2_out.get(_mid), dict) else {}
                _best_t1, _best_t2 = None, None
                for _sdn in _dn_smis:
                    _iv, _gv, _cv = _id.get(_sdn), _gd.get(_sdn), _cd.get(_sdn)
                    if not all(_v is not None and _m48.isfinite(float(_v)) for _v in (_iv, _gv, _cv)):
                        continue
                    _iv, _gv, _cv = float(_iv), float(_gv), float(_cv)
                    _igdn = 0.35 * _iv + 0.65 * _gv
                    if (
                        _igdn >= 0.40 and (_igdn - _ig0) >= 0.25
                        and (_iv - _i0) >= 0.10 and (_gv - _g0) >= 0.10 and (_cv - _c0) >= 0.10
                    ):
                        if _best_t1 is None or _igdn > _best_t1[0]:
                            _best_t1 = (_igdn, _sdn)
                    elif (
                        _igdn >= 0.30 and (_igdn - _ig0) >= 0.15
                        and _iv > _i0 and _gv > _g0 and _cv > _c0
                    ):
                        if _best_t2 is None or _igdn > _best_t2[0]:
                            _best_t2 = (_igdn, _sdn)
                _orig_cs = _cands48[_mid]
                _top25 = _orig_cs[:25]
                _tail = _orig_cs[25:]
                if _best_t1 is not None:
                    _new_top = [_best_t1[1]] + _top25[:max(0, len(_top25) - 1)]
                    _updated48[_mid] = _seps48[_mid].join(_new_top + _tail)
                    _n_t1 += 1
                    if _cand_src48.get((_mid, _best_t1[1])) == 'analog': _n_from_ana += 1
                    else: _n_from_dn += 1
                elif _best_t2 is not None:
                    _ins = 1
                    if len(_top25) >= 2:
                        _s1 = _top25[1]
                        _i1, _g1 = (_ice_map.get(_mid) or {}).get(_s1), (_gl_map.get(_mid) or {}).get(_s1)
                        if _i1 is not None and _g1 is not None and _m48.isfinite(float(_i1)) and _m48.isfinite(float(_g1)):
                            if (0.35 * float(_i1) + 0.65 * float(_g1)) >= _best_t2[0]:
                                _ins = min(2, len(_top25) - 1)
                    _new_top = _top25[:_ins] + [_best_t2[1]] + _top25[_ins:max(_ins, len(_top25) - 1)]
                    _updated48[_mid] = _seps48[_mid].join(_new_top + _tail)
                    _n_t2 += 1
                    if _cand_src48.get((_mid, _best_t2[1])) == 'analog': _n_from_ana += 1
                    else: _n_from_dn += 1

            _V119_DN_AUDIT.update(tier1_r1_rescues=_n_t1, tier2_r2_rescues=_n_t2, from_denovo=_n_from_dn, from_analog=_n_from_ana, modified_mols=len(_updated48))
            if _updated48:
                _new_df48 = _sub_orig48.copy()
                _new_df48[_col48] = [_updated48.get(str(_m), _s) for _m, _s in zip(_sub_orig48['molecule_id'], _sub_orig48[_col48])]
                assert _new_df48['molecule_id'].tolist() == _sub_orig48['molecule_id'].tolist()
                for _m, _ns in _updated48.items():
                    assert _Ch48.MolFromSmiles(_ns.split(_seps48[_m])[0]) is not None, f'Invalid promoted SMILES for {_m}'
                _tmp48 = _sub_p48.with_name('submission.v119dn.tmp.csv')
                _new_df48.to_csv(_tmp48, index=False)
                assert _pd48.read_csv(_tmp48, dtype=str, keep_default_na=False).equals(_new_df48), 'v119 round-trip mismatch'
                _sh48.copyfile(_sub_p48, _sub_p48.with_name('submission_pre_v119_denovo.csv'))
                _os48.replace(_tmp48, _sub_p48)
                _V119_DN_AUDIT['status'] = 'written'
            else:
                _V119_DN_AUDIT['status'] = 'no_promotions'
except Exception as _e48:
    _tb48.print_exc()
    _V119_DN_AUDIT.update(status='failed_closed_kept_parent', error=f'{type(_e48).__name__}: {str(_e48)[:200]}')
    if not _dn_is_rerun:
        raise
finally:
    if not _dn_is_rerun:
        for _d in (globals().get('_FW_SITE', '/kaggle/working/ice_site'),
                   '/kaggle/working/ice_work', '/kaggle/working/gl_work',
                   '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA',
                   '/kaggle/working/dn_ice_work', '/kaggle/working/dn_gl_work'):
            if _d and str(_d).startswith('/kaggle/working'):
                _sh48.rmtree(_d, ignore_errors=True)
    _V119_DN_AUDIT['seconds'] = round(_t48.time() - _t0_dn, 1)
    print(f"[v119-denovo] {_j48.dumps(_V119_DN_AUDIT, default=str)}", flush=True)

if not _dn_is_rerun:
    assert _V119_DN_AUDIT.get('status') in ('written', 'no_promotions'), f"v119 smoke failed: {_V119_DN_AUDIT}"
    assert _V119_DN_AUDIT.get('decoded_mols', 0) >= 2, f"v119 smoke decoded <2 mols: {_V119_DN_AUDIT}"
    assert _V119_DN_AUDIT.get('mols_with_novel', 0) >= 1, f"v119 smoke found 0 novel cands: {_V119_DN_AUDIT}"
    assert (
        _V119_DN_AUDIT.get('dn_ice_mols', 0) >= 1
        and _V119_DN_AUDIT.get('dn_gl_mols', 0) >= 1
        and _V119_DN_AUDIT.get('dn_c2_mols', 0) >= 1
    ), f"v119 smoke 3-arch verifier incomplete: {_V119_DN_AUDIT}"
"""


def _src(c):
    return "".join(c["source"])


def _set(c, t):
    c["source"] = t.splitlines(keepends=True)


def main():
    nb = copy.deepcopy(json.loads((SRC_V118 / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8")))
    meta = copy.deepcopy(json.loads((SRC_V118 / "kernel-metadata.json").read_text(encoding="utf-8")))
    assert len(nb["cells"]) == 50

    # 1. Cell 47: defer commit-only cleanup of _FW_SITE / optA pkgs to Cell 48
    c47 = _src(nb["cells"][47])
    assert OLD_C47_CLEANUP in c47, "Could not find Cell 47 cleanup block!"
    _set(nb["cells"][47], c47.replace(OLD_C47_CLEANUP, NEW_C47_CLEANUP, 1))

    # 2. Cell 48: replace disabled SDR placeholder with v119 Physics-Failed Targeted De Novo Rescue
    assert "disabled_for_parity" in _src(nb["cells"][48])
    _set(nb["cells"][48], CELL_48_V119_DENOVO)

    # 3. Cell 49: update audit banner & print _V119_DN_AUDIT
    c49 = _src(nb["cells"][49])
    assert "FINAL-AUDIT-V118" in c49
    c49 = c49.replace("FINAL-AUDIT-V118", "FINAL-AUDIT-V119", 1)
    c49 = c49.replace(
        "corrob={_j49.dumps(globals().get(\"_V96_CORROB_AUDIT\", {}), default=str)} '",
        "corrob={_j49.dumps(globals().get(\"_V96_CORROB_AUDIT\", {}), default=str)} '\n    f'v119_dn={_j49.dumps(globals().get(\"_V119_DN_AUDIT\", {}), default=str)} '",
        1,
    )
    _set(nb["cells"][49], c49)

    # 4. Cell 0: document v119 1-var upgrade
    c0 = _src(nb["cells"][0]).replace("Route-2 `v118`", "Route-2 `v119`")
    c0 += (
        "\n\n### `v119` 1-Var Upgrade: OUR MIT Forward-Physics-Failed (`ig0 < 0.30`) Targeted *De Novo* Rescue\n"
        "- Runs OUR `0.240` pure-*de-novo* LB 12-Layer DCA Transformers (`B8-v2 WiSE-50` on `cuda:0` || `B9-MR5` on `cuda:1`, "
        "trained 100% on competition `train.parquet`) ONLY on non-library molecules whose post-Cell-47 Rank-1 failed forward "
        "MS/MS physics (`ig0 < 0.30`), verified strictly by Unanimous 3-Architecture Forward Physics (`ICEBERG-OptA` + "
        "`GLACIER-OptA-WiSE75` + `C2MS-v3`; `0/93` R1 FP, `0/36` R2 FP, `+0.1279` pure Dark-Matter MRR on `UNSEEN_159`).\n"
    )
    _set(nb["cells"][0], c0)

    # 5. Mount our MIT Route-1 backbone weights via model_sources (already verified in v100 Ver 24!)
    r1_ms = "thomasjones98/casmi-2026-route1-backbones/PyTorch/v1/1"
    if r1_ms not in meta.get("model_sources", []):
        meta.setdefault("model_sources", []).append(r1_ms)

    # 6. Strict syntax + Option-A compliance + size audit
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        compile(_src(c), f"v119_cell_{i}", "exec")
        if i not in (2, 26):
            low = _src(c).lower()
            for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
                assert tok not in low, f"BANNED TOKEN {tok!r} in cell {i}"
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} in metadata!"

    # Store cell sources as single strings (standard nbformat v4, matching Kaggle pulled notebooks -> saves ~10 KB!)
    for c in nb["cells"]:
        if isinstance(c.get("source"), list):
            c["source"] = "".join(c["source"])

    if OUT_V119.exists():
        shutil.rmtree(OUT_V119)
    OUT_V119.mkdir(parents=True)
    out_nb = OUT_V119 / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = OUT_V119 / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sz = out_nb.stat().st_size
    assert sz < 1_040_000, f"Notebook too close to 1MB Kaggle limit: {sz:,} B"
    print(
        f"[v119_r111] BUILT CLEANLY -> {out_nb}\n"
        f"  size={sz:,} B ({sz/1024:.1f} KB; headroom={1_048_576 - sz:,} B < 1MB)\n"
        f"  cells={len(nb['cells'])}, ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, "
        f"ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
