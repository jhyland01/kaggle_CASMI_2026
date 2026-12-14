#!/usr/bin/env python3
"""Build Clean 1-Var `v146b` (Court-Guided Regio *De Novo* on `v146a`) & `v146c` (Weak-VT-DECA @R3..R10 on `v146a`).

BOTH sit strictly on top of verified `v146a` (`sanpier 0.531` Zero-Regression Bedrock + Pure Forward-Physics Super-Core,
`ds=23, ks=1, ms=0, tot=24 <= 25`), NEVER modifying live `thomasjones98/casmi26-v145-all-assets`!
  - `v146b` (`johnnyhyland/casmi26-v146b-san531-denovo-r2-ms0` or `-r1-ms0`):
      Exact `v146a` + embedded `denovo_disagreement_court_v146.py` (Court-Guided Top-3 Regio + NP-Repair +
      5-Paradigm Head-to-Head Court), passing RAW `0..1` `v10_v2` (`_C2_E160_STATE['_v10_v2_out']`) and RAW `0..1` `c2`
      (cleanly avoiding any z-score scale mismatch in `fail_sc`!).
  - `v146c` (`thomasjones98/casmi26-v146c-san531-weakvt-ms0`):
      Exact `v146a` + Pure Post-STRAT Disagreement-Gated `Weak-VT-DECA-R1Lock @R3..R10` (`out[:2] == L[:2]`,
      `Cell 34 notrestpos VT` 100.0% untouched, reading already-computed `/kaggle/working/vt_lists.json`!).

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import json
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146A_DIR = SCR / "tj_push_v146a_san531_supercore_ms0"
V146A_NB = V146A_DIR / "casmi26-v146a-san531-supercore-ms0.ipynb"
V146A_META = V146A_DIR / "kernel-metadata.json"
DN_MOD_PATH = ROOT / "route2/denovo_disagreement_court_v146.py"


def make_denovo_v146b_cell(allow_r1: bool) -> str:
    dn_src = DN_MOD_PATH.read_text(encoding="utf-8")
    ast.parse(dn_src)
    dn_b64 = base64.b64encode(zlib.compress(dn_src.encode("utf-8"), 9)).decode("ascii")
    tag = "FINAL-AUDIT-V146B-DENOVO-R1" if allow_r1 else "FINAL-AUDIT-V146B-DENOVO-R2"
    return f"""# ===== Cell 43 (`v146b`): Ensemble-Disagreement-Gated Neural De Novo (`B8+B10+B9`) + Court-Guided Top-3 Regio + 5-Paradigm Court =====
# Embeds `denovo_disagreement_court_v146.py` directly (zero dataset mutation!). Passes RAW `0..1` `v10_v2` (NOT z-scored `V10_ens`)
# and lets the court re-screen raw `0..1` `c2` for any dual-pol z-scored molecules so threshold comparisons stay 100% scale-exact!
try:
    import base64 as _dn_b64, glob as _dn_glob, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys, zlib as _dn_zl
    from pathlib import Path as _dn_Path

    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dn_root = _dn_Path('/kaggle/working')
    _dn_mod_p = _dn_root / 'denovo_disagreement_court_v146.py'
    _DN_SRC_Z = '{dn_b64}'
    _dn_mod_p.write_text(_dn_zl.decompress(_dn_b64.b64decode(_DN_SRC_Z)).decode('utf-8'), encoding='utf-8')
    if str(_dn_root) not in _dn_sys.path:
        _dn_sys.path.insert(0, str(_dn_root))

    _dn_gdir = _dn_Path(str(globals().get('_V145_GOLD_DIR') or ''))
    if not (_dn_gdir / 'backbone8_v3_paft_q75_w75_fp16.pt').is_file():
        _h = sorted(_dn_glob.glob('/kaggle/input/**/backbone8_v3_paft_q75_w75_fp16.pt', recursive=True))
        assert _h, 'Missing backbone8_v3_paft_q75_w75_fp16.pt in casmi26-v145-all-assets!'
        _dn_gdir = _dn_Path(_h[0]).parent
    _dn_v10k = _dn_Path(str(globals().get('_V145_V10_KIT_DIR') or ''))
    if not (_dn_v10k / 'v10_fwdfrag_kit.py').is_file():
        _h10 = sorted(_dn_glob.glob('/kaggle/input/**/v10_fwdfrag_kit.py', recursive=True))
        assert _h10, 'Missing v10_fwdfrag_kit.py!'
        _dn_v10k = _dn_Path(_h10[0]).parent
    _dn_tpq = _dn_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    if not _dn_tpq.exists():
        _dn_tpq = _dn_Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    assert _dn_tpq.is_file(), f'Missing test.parquet: {{_dn_tpq}}'

    # Build RAW 0..1 state dict for scale-exact 3-state failure screening (+ weak_mids!)
    _dn_c2st = globals().get('_C2_E160_STATE') or {{}}
    _dn_s36 = dict(globals().get('_V136_CELL36_STATE') or {{}})
    _dn_raw_v10 = _dn_c2st.get('_v10_v2_out') or {{}}
    _dn_raw_v9 = _dn_c2st.get('_v9_out') or _dn_s36.get('v9') or {{}}
    _dn_raw_c2 = _dn_c2st.get('_c2_raw_out') or {{
        m: d for m, d in (_dn_s36.get('c2') or {{}}).items()
        if isinstance(d, dict) and d and all((v is None or (0.0 <= float(v) <= 1.0)) for v in d.values())
    }}
    _dn_s36['v10'] = _dn_raw_v10
    _dn_s36['v9'] = _dn_raw_v9
    _dn_s36['c2'] = _dn_raw_c2
    _dn_wk_fn = globals().get('_weak_group')
    _dn_weak = set(_dn_wk_fn(str(_dn_root))) if callable(_dn_wk_fn) else set()

    import denovo_disagreement_court_v146 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v146(
        sub_path=str(_dn_root / 'submission.csv'),
        test_pq=str(_dn_tpq),
        assets_dir=str(_dn_gdir),
        v10_kit_dir=str(_dn_v10k),
        cell36_state=_dn_s36,
        drfp_z=globals().get('_V132_DRFP_Z') or {{}},
        fp_bits=globals().get('_V132_FP_BITS'),
        is_rerun=_dn_is_rr,
        allow_r1={bool(allow_r1)},
        enable_regio_refine=True,
        weak_mids=_dn_weak,
        max_mols_rerun=220,
        max_mols_smoke=4,
        max_budget_s=1500.0 if _dn_is_rr else 360.0,
        nb_t0=globals().get('NB_T0'),
        ice_fuse=globals().get('_V134_ICE_FUSE'),
        gl_fuse=globals().get('_V134_GL_FUSE'),
        gl_h1n1_fn=globals().get('_V134_GL_H1N1'),
        ice_pkg=globals().get('_V134_ICE_PKG'),
        gl_pkg=globals().get('_V134_GL_PKG'),
        site_dir=globals().get('_V134_SITE_DIR'),
        xargs=globals().get('_V134_XARGS', ()),
    )
    print('[{tag}]', _dn_json.dumps(_dn_aud, default=str), flush=True)
    if not _dn_is_rr:
        assert _dn_aud.get('status') == 'applied' and _dn_aud.get('gen_mols', 0) >= 1 and _dn_aud.get('r1_changed', 0) == 0, f'v146b smoke fail: {{_dn_aud}}'
except Exception as _dn_e:
    import os as _dn_oe, traceback as _dn_tb
    _dn_tb.print_exc()
    print('[{tag}] fallback unchanged:', repr(_dn_e)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


CELL43_WEAK_VT_V146C = """# ===== Cell 43 (`v146c`): Pure Post-STRAT Disagreement-Gated `Weak-VT-DECA-R1Lock @R3..R10` =====
# `Cell 34 notrestpos VT` stays 100.0% byte-identical to `sanpier 0.531`! Rank 1 AND Rank 2 are 100.0% LOCKED (`out[:2] == L[:2]`)!
# Reads already-computed `/kaggle/working/vt_lists.json` for `weak` (`restpos`) molecules ONLY, gates on
# `vt_margin > 0.75` AND DB Rank-1 physics weakness (`c2_r1 < 0.55` or `v10_r1 < 0.50`, `< 6%` In-Pool fire!),
# re-ranks up to 30 virtual candidates with `s_base + 0.40*z(DreamsFP-D2) + 0.45*z(C2MS-v6) + 0.35*z(V10-v2)`,
# and inserts up to 8 novel virtual structures strictly at Ranks 3..10!
def _run_weak_vt_deca_v146c(work='/kaggle/working', g=None):
    import glob as _gl, json as _js, math as _m, os as _o, shutil as _sh, sys as _sys, time as _t
    from collections import defaultdict as _dd
    from pathlib import Path as _Path
    import numpy as _np, pandas as _pd, torch as _torch
    from rdkit import Chem as _Chem, RDLogger as _RL
    from rdkit.Chem.inchi import MolToInchiKey as _IK
    from rdkit.Chem.MolStandardize import rdMolStandardize as _MS
    _RL.DisableLog('rdApp.*')
    g = globals() if g is None else g
    _t0 = _t.time()
    _is_rr = bool(_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(g.get('IS_RERUN', False))
    _sub_p = _o.path.join(work, 'submission.csv')
    _vt_p = _o.path.join(work, 'vt_lists.json')
    if not _o.path.isfile(_vt_p):
        print('[AUDIT-V146C-WEAK-VT-R3TO10] no vt_lists.json: skipped', flush=True)
        return {'status': 'no_vt_lists', 'applied': False, 'r1_changed': 0, 'r2_changed': 0}

    _sub = _pd.read_csv(_sub_p, dtype=str, keep_default_na=False)
    _R = _js.load(open(_vt_p, encoding='utf-8'))
    _weak_fn = g.get('_weak_group')
    _weak_set = set(_weak_fn(work)) if callable(_weak_fn) else set()
    _c2st = g.get('_C2_E160_STATE') or {}
    _s36 = g.get('_V136_CELL36_STATE') or {}
    _lm = _s36.get('lib_max') or {}
    _v10_raw = _c2st.get('_v10_v2_out') or {}
    _c2_raw = {
        m: d for m, d in (_s36.get('c2') or {}).items()
        if isinstance(d, dict) and d and all((v is None or (0.0 <= float(v) <= 1.0)) for v in d.values())
    }
    _drz = g.get('_V132_DRFP_Z') or {}
    _fpb = g.get('_V132_FP_BITS')

    _gdir = _Path(str(g.get('_V145_GOLD_DIR') or ''))
    if not (_gdir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt').is_file():
        _h = sorted(_gl.glob('/kaggle/input/**/c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt', recursive=True))
        assert _h, 'Missing casmi26-v145-all-assets!'
        _gdir = _Path(_h[0]).parent
    _v10k_dir = _Path(str(g.get('_V145_V10_KIT_DIR') or ''))
    if not (_v10k_dir / 'v10_fwdfrag_kit.py').is_file():
        _h10 = sorted(_gl.glob('/kaggle/input/**/v10_fwdfrag_kit.py', recursive=True))
        assert _h10, 'Missing v10_fwdfrag_kit.py!'
        _v10k_dir = _Path(_h10[0]).parent
    _tpq = _Path(str(_s36.get('test_pq') or ''))
    if not _tpq.is_file():
        _tpq = _Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
        if not _tpq.is_file():
            _tpq = _Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')

    for _p in (str(_gdir), str(_v10k_dir)):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)
    import c2ms_cell47_helper_v5 as _c2h
    from route2.v83_pool_fusion import compute_fpnet_bits as _cfb
    import magma_v2_kit as _mk, v6_phys_kit as _v6k, v10_fwdfrag_kit as _v10k

    _te = _MS.TautomerEnumerator()
    _kcache = {}
    def _tk14(s):
        if s not in _kcache:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                _kcache[s] = _IK(_te.Canonicalize(m))[:14] if m is not None else ''
            except Exception:
                _kcache[s] = ''
        return _kcache[s]

    def _zs(vals):
        a = _np.asarray(vals, dtype=_np.float64)
        ok = _np.isfinite(a)
        if int(ok.sum()) < 2: return _np.zeros_like(a)
        sd = float(a[ok].std())
        if sd <= 1e-9: return _np.zeros_like(a)
        return _np.where(ok, (a - float(a[ok].mean())) / sd, 0.0)

    # Pass 1: select `weak` molecules clearing `vt_margin > 0.75` AND DB Rank-1 physics weakness
    _margin_thr = 0.75 if _is_rr else -1e9
    _cands_to_score = {}
    _meta = {}
    _n_weak_in_vt = 0
    for _mid, _raw in zip(_sub['molecule_id'].astype(str), _sub['smiles']):
        if _is_rr and (_mid not in _weak_set):
            continue
        _d = _R.get(_mid)
        if not _d or not _d.get('smiles'):
            continue
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 2 or _L[0] in ('', 'C', 'CC', 'CCC'):
            continue
        _n_weak_in_vt += 1
        if _is_rr and float(_lm.get(_mid, 0.0)) >= 0.825:
            continue
        _sd = float(_d.get('fz_sd') or 1.0)
        _mu = float(_d.get('fz_mean') or 0.0)
        _tz = [(float(f) - _mu) / _sd for f in (_d.get('tower_fz') or []) if f is not None and _m.isfinite(float(f))]
        _best_p = max(_tz) if _tz else -50.0
        _smis_v = list(_d['smiles'])[:30]
        _s_raw = [float(x) for x in (_d.get('s') or [])[:len(_smis_v)]]
        if len(_s_raw) < 2:
            continue
        _margin = max(_s_raw) - _best_p
        if _margin <= _margin_thr:
            continue
        # Disagreement / DB Rank-1 physics weakness gate (`c2_r1 < 0.55` OR `v10_r1 < 0.50`) on rerun
        if _is_rr:
            _c2r1 = (_c2_raw.get(_mid) or {}).get(_L[0])
            _v10r1 = (_v10_raw.get(_mid) or {}).get(_L[0])
            _c2_ok = (_c2r1 is not None and _m.isfinite(float(_c2r1)))
            _v10_ok = (_v10r1 is not None and _m.isfinite(float(_v10r1)))
            if _c2_ok and _v10_ok and float(_c2r1) >= 0.55 and float(_v10r1) >= 0.50:
                continue
        _s_base = [float(x) for x in (_d.get('sn') or _s_raw)[:len(_smis_v)]]
        if len(_s_base) != len(_smis_v):
            _s_base = _s_raw
        _cands_to_score[_mid] = _smis_v
        _meta[_mid] = (_L, _smis_v, _s_base, _margin)
        if (not _is_rr) and len(_cands_to_score) >= 6:
            break

    _c2p_m, _c2n_m, _v10_m = {}, {}, {}
    if _cands_to_score:
        _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
        _c2p_pt = _gdir / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt'
        _c2n_pt = _gdir / 'c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt'
        _c2p_m, _c2n_m, _ = _c2h.score_dual_polarity_c2ms(
            _tpq, _cands_to_score, _c2p_pt, c2ms_neg_ckpt=_c2n_pt, device=_torch.device(_dev), batch_size=128
        )
        if _dev == 'cuda': _torch.cuda.empty_cache()

        # Score triggered virtual candidates with OUR 2-Seed V10-v2
        _v10_ckpts = [str(_gdir / 'v10_ccbync_v2_s1_q0.70_best.pt'), str(_gdir / 'v10_ccbync_v2_s2_q0.75_live.pt')]
        _tdf = _pd.read_parquet(_tpq)
        _tdf = _tdf[_tdf['molecule_id'].astype(str).isin(set(_cands_to_score.keys()))]
        _qrows = {}
        for _r in _tdf.itertuples(index=False):
            _qrows.setdefault(str(_r.molecule_id), []).append(_r)
        _dummy = _v6k.smiles_to_graph('C', max_atoms=96)
        _gc, _fc, _fc255, _ec = {}, {}, {}, {}
        for _cs in _cands_to_score.values():
            for _s in _cs:
                if _s not in _fc:
                    _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                    _fc[_s] = _fi
                    _mol = _Chem.MolFromSmiles(str(_s))
                    _ec[_s] = _np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_np.uint8) if (_fi is not None and _mol is not None) else _np.zeros(1, dtype=_np.uint8)
                if _s not in _gc:
                    _gc[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)
        _amp = (_dev == 'cuda')
        _dt = _torch.bfloat16 if (_amp and _torch.cuda.is_bf16_supported()) else _torch.float16
        for _vp in _v10_ckpts:
            _vck = _torch.load(_vp, map_location=_dev, weights_only=False)
            _vnet = _v10k.V10TimsFwdFragGPS(_vck['cfg']).to(_dev)
            _vnet.load_state_dict(_vck['state_dict'], strict=True); _vnet.eval()
            with _torch.inference_mode():
                for _mid, _cs in _cands_to_score.items():
                    _rows = _qrows.get(_mid, [])[:16]
                    if not _rows or len(_cs) < 2: continue
                    _gs, _vg = [], []
                    for _s in _cs:
                        _g = _gc.get(_s)
                        if _g is None: _gs.append(_dummy); _vg.append(False)
                        else: _gs.append(_g); _vg.append(True)
                    if sum(_vg) < 2: continue
                    _K = len(_cs)
                    _gb = _v6k.collate_graphs(_gs, _torch.device(_dev))
                    with _torch.autocast(device_type='cuda', dtype=_dt, enabled=_amp):
                        _H, _av, _gm, _adj, _ae = _vnet.encode_graphs(_gb, edge_drop=0.0)
                    _Ag = _H.shape[1]
                    _mrl, _ffl, _fml, _ell, _fnl = [], [], [], [], []
                    for _s in _cs:
                        _fi = _fc.get(_s)
                        if _fi is not None and len(_fi['mass']) > 255:
                            if _s not in _fc255: _fc255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                            _fi = _fc255[_s]
                        _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi, max_atoms=_Ag, max_frags=256)
                        _mrl.append(_mr); _ffl.append(_ff); _fml.append(_fm); _ell.append(_ec[_s]); _fnl.append(_fn)
                    _mk_n = max(max(_fnl), 1)
                    _mrt = _torch.zeros((_K, _mk_n, _Ag), dtype=_torch.float32, device=_dev)
                    _fft = _torch.zeros((_K, _mk_n, 11), dtype=_torch.float32, device=_dev)
                    _fvt = _torch.zeros((_K, _mk_n), dtype=_torch.bool, device=_dev)
                    for _ci in range(_K):
                        _fn = _fnl[_ci]
                        if _fn > 0:
                            _mrt[_ci, :_fn, :_Ag] = _torch.from_numpy(_mrl[_ci][:, :_Ag]).to(_dev)
                            _fft[_ci, :_fn] = _torch.from_numpy(_ffl[_ci]).to(_dev)
                            _fvt[_ci, :_fn] = True
                    _cg = _dd(list)
                    for _r in _rows:
                        try:
                            _prec = float(_r.precursor_mz)
                            if not _np.isfinite(_prec) or _prec <= 0: continue
                            _mz = _v6k.array_value(_r.ms2_mzs).astype(_np.float64)
                            _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_np.float64)
                            if len(_mz) != len(_it) or len(_mz) < 2: continue
                            _ad = str(getattr(_r, 'adduct', '') or '')
                            _aid = _v6k.adduct_to_index(_ad)
                            _pi = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                            _cv, _ck = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                            _cg[(_ad, _aid, round(float(_cv)/5.0)*5.0, int(_ck > 0.5), _pi, round(_prec, 1))].append((_mz, _it, _prec))
                        except Exception:
                            continue
                    if not _cg: continue
                    _sct = _np.zeros(_K, dtype=_np.float64); _nsp = 0
                    for (_ad, _aid, _cer, _cki, _pi, _prr), _spl in _cg.items():
                        _, _cha = _v10k.get_ion_channel_offsets_v10(_ad, _pi)
                        with _torch.autocast(device_type='cuda', dtype=_dt, enabled=_amp):
                            _c10 = _vnet.encode_condition(
                                _torch.full((_K,), _aid, dtype=_torch.long, device=_dev),
                                _torch.full((_K,), float(_cer), dtype=_torch.float32, device=_dev),
                                _torch.full((_K,), float(_cki), dtype=_torch.float32, device=_dev),
                                _torch.full((_K,), float(_pi), dtype=_torch.float32, device=_dev),
                                _torch.ones((_K,), dtype=_torch.float32, device=_dev),
                                _torch.full((_K,), float(_prr), dtype=_torch.float32, device=_dev),
                            )
                            _p10 = _vnet.predict_from_graph_tokens(_H, _av, _gm, _adj, _ae, _mrt, _fft, _fvt, _c10, _torch.from_numpy(_cha).to(_dev).unsqueeze(0).expand(_K, -1))
                        _p10n = _p10.float().cpu().numpy()
                        _fgl = [_v10k.compute_frag_channel_gate(_mrl[_ci], _ell[_ci], _cha)[0] if _fnl[_ci] > 0 else None for _ci in range(_K)]
                        for _mz, _it, _prec in _spl:
                            for _ci in range(_K):
                                if _fnl[_ci] == 0: continue
                                _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(_mz, _it, _prec, _pi, _ad, _fml[_ci], _fgl[_ci], _p10n[_ci, :_fnl[_ci], :], ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                                _sct[_ci] += _c75
                            _nsp += 1
                    if _nsp > 0:
                        _acc = _v10_m.setdefault(_mid, {})
                        for _i, _s in enumerate(_cs):
                            if _vg[_i]:
                                _acc[_s] = _acc.get(_s, 0.0) + float(_sct[_i] / _nsp) / len(_v10_ckpts)
            del _vnet, _vck
            if _dev == 'cuda': _torch.cuda.empty_cache()

    _new_col = []
    _n_changed = _n_r1_ch = _n_r2_ch = 0
    for _mid, _raw in zip(_sub['molecule_id'].astype(str), _sub['smiles']):
        if _mid not in _meta:
            _new_col.append(_raw); continue
        _L, _smis_v, _s_base, _margin = _meta[_mid]
        _zm = _drz.get(_mid)
        _dr_arr = _np.full(len(_smis_v), _np.nan, dtype=_np.float64)
        if _zm is not None and _fpb is not None:
            for _i, _s in enumerate(_smis_v):
                _fv = _cfb(_s, _fpb)
                if _fv is not None: _dr_arr[_i] = float(_fv @ _zm)
        _dp, _dn, _dv = _c2p_m.get(_mid) or {}, _c2n_m.get(_mid) or {}, _v10_m.get(_mid) or {}
        _c2p_a = [float(_dp[s]) if (s in _dp and _dp[s] is not None) else _np.nan for s in _smis_v]
        _c2n_a = [float(_dn[s]) if (s in _dn and _dn[s] is not None) else _np.nan for s in _smis_v]
        _v10_a = [float(_dv[s]) if (s in _dv and _dv[s] is not None) else _np.nan for s in _smis_v]
        _comb = _np.asarray(_s_base, dtype=_np.float64).copy()
        if sum(_m.isfinite(x) for x in _dr_arr) >= 2:
            _comb = _comb + 0.40 * _zs(_dr_arr)
        _hp = sum(_m.isfinite(x) for x in _c2p_a) >= 2
        _hn = sum(_m.isfinite(x) for x in _c2n_a) >= 2
        if _hp and _hn:
            _comb = _comb + 0.45 * (0.60 * _zs(_c2p_a) + 0.40 * _zs(_c2n_a))
        elif _hp:
            _comb = _comb + 0.45 * _zs(_c2p_a)
        elif _hn:
            _comb = _comb + 0.45 * _zs(_c2n_a)
        if sum(_m.isfinite(x) for x in _v10_a) >= 2:
            _comb = _comb + 0.35 * _zs(_v10_a)
        _ord = _np.argsort(-_comb, kind='stable')
        # Strict Ranks 3..10 insertion (`out[:2] == L[:2]` ALWAYS LOCKED!)
        _head = list(_L[:2])
        _seen_k = {_tk14(s) for s in _head if _tk14(s)}
        _seen_s = set(_head)
        _ins = []
        for _jj in _ord:
            _s = _smis_v[int(_jj)]
            if not _s or ';' in _s or _s in _seen_s:
                continue
            _k = _tk14(_s)
            if _k and _k in _seen_k:
                continue
            _seen_s.add(_s)
            if _k: _seen_k.add(_k)
            _ins.append(_s)
            if len(_ins) >= 8:
                break
        _tail = []
        for _s in _L[2:]:
            if _s in _seen_s:
                continue
            _k = _tk14(_s)
            if _k and _k in _seen_k:
                continue
            _seen_s.add(_s)
            if _k: _seen_k.add(_k)
            _tail.append(_s)
        _out_L = (_head + _ins + _tail)[:25]
        assert _out_L[:2] == _L[:2] and 1 <= len(_out_L) <= 25 and len(set(_out_L)) == len(_out_L)
        if _out_L != _L:
            _n_changed += 1
        if _out_L[0] != _L[0]: _n_r1_ch += 1
        if _out_L[1] != _L[1]: _n_r2_ch += 1
        _new_col.append(';'.join(_out_L) if _is_rr else _raw)

    if _is_rr and _n_changed > 0:
        _res = _sub.assign(smiles=_new_col)
        assert len(_res) == len(_sub)
        _sh.copyfile(_sub_p, _o.path.join(work, 'submission_pre_v146c_weakvt.csv'))
        _tmp = _sub_p + '.wvt_tmp'
        _res.to_csv(_tmp, index=False)
        assert _pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_res)
        _o.replace(_tmp, _sub_p)

    _aud = dict(
        tag='AUDIT-V146C-WEAK-VT-R3TO10', is_rerun=_is_rr, applied=bool(_is_rr and _n_changed > 0),
        weak_in_vt=_n_weak_in_vt, triggered=len(_cands_to_score), c2_pos=len(_c2p_m), c2_neg=len(_c2n_m),
        v10_scored=len(_v10_m), changed=_n_changed, r1_changed=_n_r1_ch, r2_changed=_n_r2_ch,
        seconds=round(_t.time() - _t0, 2),
    )
    print('[AUDIT-V146C-WEAK-VT-R3TO10]', _js.dumps(_aud), flush=True)
    if not _is_rr and _cands_to_score:
        assert _aud['r1_changed'] == 0 and _aud['r2_changed'] == 0 and (_aud['c2_pos'] >= 1 or _aud['c2_neg'] >= 1) and _aud['v10_scored'] >= 1, f'Weak-VT smoke fail: {_aud}'
    return _aud


try:
    _run_weak_vt_deca_v146c()
except Exception as _wvt_e:
    import os as _wvt_oe, traceback as _wvt_tb
    _wvt_tb.print_exc()
    print('[AUDIT-V146C-WEAK-VT-R3TO10] fallback unchanged:', repr(_wvt_e)[:200], flush=True)
    if not (bool(_wvt_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def write_variant(out_dir: Path, slug: str, title: str, owner: str, extra_cell_src: str, cell_id: str, header_extra: str) -> Path:
    nb = json.loads(V146A_NB.read_text(encoding="utf-8"))
    nb["metadata"].pop("kaggle", None)
    nb["cells"][0]["source"] = ["".join(nb["cells"][0]["source"]) + "\n" + header_extra]
    ast.parse(extra_cell_src)
    # Insert right BEFORE the final V66AG proof cell (last cell)
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [extra_cell_src],
    }
    nb["cells"].insert(len(nb["cells"]) - 1, new_cell)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            c["execution_count"] = None
            c["outputs"] = []
        else:
            c.pop("execution_count", None)
            c.pop("outputs", None)

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_txt = json.dumps(nb, ensure_ascii=False, separators=(",", ":"))
    nb_path.write_text(nb_txt, encoding="utf-8")
    kb = len(nb_txt.encode("utf-8")) / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.1f} KB!"

    meta = json.loads(V146A_META.read_text(encoding="utf-8"))
    meta["id"] = f"{owner}/{slug}"
    meta["title"] = title
    meta["code_file"] = nb_path.name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_v146_bc] OK! {nb_path} ({kb:.1f} KB, {len(nb['cells'])} cells, id={meta['id']}, ds={len(meta['dataset_sources'])}, ms=0)")
    return nb_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-r1", choices=("false", "true", "both"), default="both")
    args = ap.parse_args()
    assert V146A_NB.is_file(), "Build v146a first!"

    if args.allow_r1 in ("false", "both"):
        write_variant(
            SCR / "jh_push_v146b_san531_denovo_r2_ms0",
            "casmi26-v146b-san531-denovo-r2-ms0",
            "CASMI26 v146b san531 DeNovo R2 ms0",
            "johnnyhyland",
            make_denovo_v146b_cell(allow_r1=False),
            "v146b-denovo-r2-court",
            "- **`v146b` Clean 1-Var Addition (`allow_r1=False`)**: Ensemble-Disagreement-Gated `B8-PAFT + B10-MS + B9-PAFT` + 1-Edit Mass Repair + Court-Guided Top-3 Regio Refinement + 5-Paradigm Head-to-Head Court (`@R2`, R1 100% locked).\n",
        )
    if args.allow_r1 in ("true", "both"):
        write_variant(
            SCR / "jh_push_v146b_san531_denovo_r1_ms0",
            "casmi26-v146b-san531-denovo-r1-ms0",
            "CASMI26 v146b san531 DeNovo R1 ms0",
            "johnnyhyland",
            make_denovo_v146b_cell(allow_r1=True),
            "v146b-denovo-r1-court",
            "- **`v146b` Clean 1-Var Addition (`allow_r1=True`)**: Ensemble-Disagreement-Gated `B8-PAFT + B10-MS + B9-PAFT` + 1-Edit Mass Repair + Court-Guided Top-3 Regio Refinement + Unanimous `5/5` Chasm Court (`@R1` + `@R2`).\n",
        )
    write_variant(
        SCR / "tj_push_v146c_san531_weakvt_ms0",
        "casmi26-v146c-san531-weakvt-ms0",
        "CASMI26 v146c san531 WeakVT ms0",
        "thomasjones98",
        CELL43_WEAK_VT_V146C,
        "v146c-weak-vt-deca-r3to10",
        "- **`v146c` Clean 1-Var Addition**: Pure Post-STRAT Disagreement-Gated `Weak-VT-DECA-R1Lock @R3..R10` (`out[:2] == L[:2]`, `Cell 34 notrestpos VT` 100% untouched).\n",
    )


if __name__ == "__main__":
    main()
