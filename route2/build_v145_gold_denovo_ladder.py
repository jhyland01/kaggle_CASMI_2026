#!/usr/bin/env python3
"""Build 100% Clean, Live-LB-Hardened Day-5 Gold-to-`#1` Ladder `v145a`, `v145b`, `v145c` (`ms = 0`, `ds = 22`, `TOT = 24`!).

STRICT LIVE-LB RCA GUARANTEES (verified by `v143a=0.525`, `v144a=0.525`, `v144c=0.512` [-0.013], `v138b=0.513` [-0.012], `v140a=0.498` [-0.027]):
  1. **100% UNTOUCHED `Cell 6` (`FROZEN_B64` / `FROZEN_SHA256`)** — ZERO `Pre-STRAT FROZEN c41` edits!
  2. **ZERO `ccbync_novel_extlib_2026.npz`** (salt bomb), **ZERO `dreams_r1lock_tail_helper.py`** (`-0.012`),
     **ZERO `VT Stage-1 alpha=0.40` / `VT-DECA`** (`-0.013` / `-0.027`), **ZERO single-model `EXP E`**!
  3. **Brand-new isolated team dataset `thomasjones98/casmi26-v145-all-assets`** (NEVER touches live `casmi26-v138-all-assets`!).
  4. **Fixed `NB_T0` session time guards** across all late cells (no dead `T0` lookups!).

EXACT 1-VARIABLE CAUSAL LADDER ON TOP OF CLEAN `v144a = 0.525`:
  - **`v145a` (Clean `0.00s`-Extra-GPU Core Upgrade — Target `0.534–0.542`)**:
      * Drop-in **`2-Seed V10-FwdFrag-CCBYNC-v2`** (`v10_ccbync_v2_s1_q0.70_best.pt` + `v10_ccbync_v2_s2_q0.75_live.pt`, 5/5 Grand Slam!)
      * Drop-in **`2-Seed Multi-Spec V11-IsomerCross-CCBYNC-v2`** (`v11_ccbync_v2_s1ms_q0.70_best.pt` + `v11_ccbync_v2_s2_q0.75_ema.pt`, `+0.009` joint DECA_N, `+0.116` NEG0, `+0.028` expA!)
      * **`5-Arch Consensus FCLC`** (`+DreamsFP-D2, min_z>=0.20` -> `0/150` adversarial POS R1 FPs!)
      * **FIXED Cell 38 NEG Swap (`v145` Champion: `5-arch min > 0.00`: `V10-v2 + C2MS-v6 + 4-Arm ICPhys-v4 + DreamsFP-D2 + raw 0.78*GL-v6-NEG + 0.22*ICE-v4-NEG`, `cap=15`)**
        -> `dMRR = +0.0228` vs `-0.0007` in `v143a`/`v144a` (`+0.0235` gain, 70% prec, ALL 3/3 folds > `+0.020`, reclaiming & surpassing `sanpier 0.531`'s `+0.004`!)
      * **`Weak-SF-R1Lock`** (`NB_T0` fixed, 0 R1 changes, 9/9 folds) + **`Weak Max25 AN2-DR+C2 @R2`** (proven live-safe in `v144a = 0.525`!)
  - **`v145b` (Pure 1-Var Neural *De Novo* R1-LOCKED `@R2` — Target `0.548–0.558+` GOLD!)**:
      * Exact `v145a` + **Ensemble-Disagreement-Gated Multi-Backbone Neural *De Novo* (`B8-PAFT + B10-MS + B9-PAFT` + 1-Edit Exact-Mass Repair) + 5-Paradigm Court (`allow_r1=False`, `r1_changed == 0` GUARANTEED!)**
      * Verified zero-leakage: `0/30` VT-hit FPs on `DM-200`, `0/129` In-Pool R1 FPs & `+0.0186` NET MRR (3/3 folds) on `UNSEEN_159`!
  - **`v145c` (Pure 1-Var Unanimous `5/5` Chasm Court `@R1` — Target `0.560–0.578+` TOP-3 / `#1`!)**:
      * Exact `v145b` with ONLY `allow_r1=True` (`5/5` unanimous `GL-v5 + ICE-v3 + C2MS-v6 + V10-v2 + DreamsFP-D2`, `d_gl>=0.08, d_ice>=0.08, d_c2>=0.08, d_v10>=0.05, d_dr>0, c2_db_r1<0.50, v10_db_r1<0.55, lib_max<0.70`)
      * Verified zero-leakage: `20 TP / 1 FP` (`+0.0310` NET MRR, ALL 3/3 folds `> +0.023` on `UNSEEN_159`, even before adding `V10-v2` + `DreamsFP-D2`!)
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

from route2.build_v138_deca10p_ms0 import SRC_BASE, patch_cell17_nist_hardening
from route2.build_v142_an2_drc2_super import build_v142_cell40b_weak_an2_drc2
from route2.build_v144_clean_gold_ladder import (
    build_v144_cell36_an2_drc2_fixed,
    build_v144b_cell_weak_sf_r1lock,
)

PRIVATE_V145_DS = "thomasjones98/casmi26-v145-all-assets"


def build_v145_cell36_v10v2_v11v2(enable_5flc: bool = True) -> str:
    """Upgrades `v144` Cell 36 (`DECA-10P` + `AN2-DR+C2` + `5-Arch FCLC`) with drop-in
    `2-Seed V10-FwdFrag-CCBYNC-v2` and `2-Seed Multi-Spec V11-IsomerCross-CCBYNC-v2` (0.00s extra GPU!)."""
    code = build_v144_cell36_an2_drc2_fixed(
        w_lgb=0.10, w_dr=1.00, w_c2=1.00, enable_4flc=True, enable_5flc=enable_5flc, w_v2=0.85,
    )
    code = code.replace("_TAG = 'v144_an2drc2_deca10p_4fclc'", "_TAG = 'v145_v10v2_v11v2_deca10p_5fclc'", 1)

    old_ckpts = """        _v10_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]
        _audit['n_v10_seeds'] = len(_v10_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)"""

    new_ckpts = """        _v10_v2_s1 = _gold_dir / 'v10_ccbync_v2_s1_q0.70_best.pt'
        _v10_v2_s2 = _gold_dir / 'v10_ccbync_v2_s2_q0.75_live.pt'
        _v11_v2_s1 = _gold_dir / 'v11_ccbync_v2_s1ms_q0.70_best.pt'
        _v11_v2_s2 = _gold_dir / 'v11_ccbync_v2_s2_q0.75_ema.pt'
        assert _v10_v2_s1.is_file() and _v10_v2_s2.is_file(), f'Missing V10-v2 checkpoints in {_gold_dir}!'
        assert _v11_v2_s1.is_file() and _v11_v2_s2.is_file(), f'Missing V11-v2 checkpoints in {_gold_dir}!'
        _v10_ckpts = [str(_v10_v2_s1), str(_v10_v2_s2)]
        _v11_ckpts = [(str(_v11_v2_s1), 0.55), (str(_v11_v2_s2), 0.45)]
        _audit['n_v10_seeds'] = len(_v10_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)
        _audit['v10_v2_active'] = True
        _audit['v11_v2_active'] = True
        _audit['v10_ckpts'] = [_v10_v2_s1.name, _v10_v2_s2.name]
        _audit['v11_ckpts'] = [_v11_v2_s1.name, _v11_v2_s2.name]
        globals()['_V145_GOLD_DIR'] = str(_gold_dir)
        globals()['_V145_V10_KIT_DIR'] = str(_ig_Path(_v10_hits[0]).parent)"""

    assert old_ckpts in code, "old_ckpts anchor missing in Cell 36!"
    code = code.replace(old_ckpts, new_ckpts, 1)

    old_smoke_assert = "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v11_scored'] >= 1, f'V10/V11 missing: {_audit}'"
    new_smoke_assert = (
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v11_scored'] >= 1, f'V10/V11 missing: {_audit}'\n"
        "            assert _audit.get('v10_v2_active') and _audit.get('v11_v2_active'), f'V10-v2/V11-v2 not active: {_audit}'"
    )
    assert old_smoke_assert in code, "old_smoke_assert missing in Cell 36!"
    code = code.replace(old_smoke_assert, new_smoke_assert, 1)

    ast.parse(code)
    return code


def build_v145_cell_neg5_swap(
    min_margin: float = 0.00,
    cap: int = 15,
    lib_guard: float = 0.825,
    audit_tag: str = "AUDIT-V145-NEG5-SWAP",
) -> str:
    """FIXED Post-STRAT ICE-Blind/NEG Rank-1 Swap (`v145` Champion from `bench_v145_cell38_neg_swap.py`):
    5-arch unanimous (`min > 0.00`, `cap = 15`, `lib_guard = 0.825`, VT R1 shielded):
      1. `V10-FwdFrag-CCBYNC-v2`
      2. `C2MS-v6 DualPol`
      3. `4-Arm ICPhys-v4`
      4. `DreamsFP-D2`
      5. Raw-blended negative forward physics `0.78 * GL-v6-NEG + 0.22 * ICE-v4-NEG`
         (eliminates noisy separate `ice_neg` + choking `min >= 0.25σ`!)
    Zero-leakage verified on `valNP150_NEG` (n=133): `dMRR = +0.0228` vs `-0.0007` in `v143a/v144a`
    (`+0.0235` gain, 70.0% precision 7TP/3FP, ALL 3/3 folds > +0.020, adv FP 8.3%)!"""
    code = f"""# ===== Cell Swap-v145: Post-STRAT 5-Arch Unanimous (min>{min_margin:.2f}) ICE-Blind/NEG Swap (v145 Champion!) =====
try:
    import collections as _c39c, json as _c39j, math as _c39m, os as _c39o, shutil as _c39sh, time as _c39t, traceback as _c39tb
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
    _N4_KEYS = ('v10', 'c2', 'icp', 'dreams')
    _N4 = [_S39.get(k) or {{}} for k in _N4_KEYS]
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

        # 4 core neural/physics paradigms: V10-v2, C2MS-v6, 4-Arm ICPhys-v4, DreamsFP-D2
        _Zs = [_zmap(_L, d.get(_mid) or {{}}) for d in _N4]
        if not all(_lead in z for z in _Zs):
            continue

        # 5th paradigm: raw-blended 0.78*GL-v6-NEG + 0.22*ICE-v4-NEG (fallback to single finite if only one present!)
        _gd_n = _GLN39.get(_mid) or {{}}
        _id_n = _ICN39.get(_mid) or {{}}
        _fw_b = {{}}
        for _s in _L:
            _vg, _vi = _fval(_gd_n.get(_s)), _fval(_id_n.get(_s))
            if _c39m.isfinite(_vg) and _c39m.isfinite(_vi):
                _fw_b[_s] = 0.78 * _vg + 0.22 * _vi
            elif _c39m.isfinite(_vg):
                _fw_b[_s] = _vg
            elif _c39m.isfinite(_vi):
                _fw_b[_s] = _vi
        _zfw = _zmap(_L, _fw_b)
        if _lead in _zfw:
            _Zs.append(_zfw)

        _kl = _taut_k14(_lead)
        _best_c, _best_m, _best_mean = None, -1e9, -1e9
        for _c in _same:
            if not all(_c in z for z in _Zs):
                continue
            _kc = _taut_k14(_c)
            if _kl and _kc and _kl == _kc:
                continue
            _ds = [z[_c] - z[_lead] for z in _Zs]
            _mm = min(_ds)
            if _mm > {min_margin:.4f}:
                _mn = sum(_ds) / len(_ds)
                if (_mm, _mn) > (_best_m, _best_mean):
                    _best_c, _best_m, _best_mean = _c, _mm, _mn
        if _best_c is not None:
            _st39[f'eligible_{{len(_Zs)}}arch'] += 1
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

    if _n_changed > 0 and _is_rr_39:
        _cur39 = _sub39.assign(smiles=_out_col)
        _c39sh.copyfile(_sub_p39, '/kaggle/working/submission_pre_v145_swap.csv')
        _tmp39 = _sub_p39 + '.v145_swap.tmp'
        _cur39.to_csv(_tmp39, index=False)
        assert _c39pd.read_csv(_tmp39, dtype=str, keep_default_na=False).equals(_cur39)
        _c39o.replace(_tmp39, _sub_p39)

    _aud39 = dict(
        tag='{audit_tag}',
        extlib_removed=True,
        mode='5arch_raw_fw_blend_min_gt_{min_margin:.2f}',
        is_rerun=_is_rr_39,
        state_ok=bool(_S39),
        n_scored_models={{k: len(_S39.get(k) or {{}}) for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')}},
        min_margin={min_margin:.2f},
        cap={cap},
        lib_guard={lib_guard:.3f},
        eligible=len(_cands_fire),
        would_fire=len(_picks39),
        applied_swaps=_n_changed,
        counts=dict(_st39),
        seconds=round(_c39t.time() - _t0_c39, 2),
    )
    print(f'[{audit_tag}] {{_c39j.dumps(_aud39)}}', flush=True)
    if not _is_rr_39:
        assert _aud39['state_ok'] and all(_aud39['n_scored_models'][k] >= 1 for k in ('v10', 'v11', 'c2', 'icp', 'dreams', 'gl_neg', 'ice_neg')), f'v145 swap smoke fail: {{_aud39}}'
except Exception as _e39:
    import os as _os39_e, traceback as _tb39
    _tb39.print_exc()
    print(f'[v145_swap] fallback unchanged: {{type(_e39).__name__}}: {{str(_e39)[:200]}}', flush=True)
    if not (bool(_os39_e.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def patch_v145_asset_paths_and_nbt0(code: str) -> str:
    """Replace any hardcoded v138/v145 dataset path with mount-agnostic `_V145_GOLD_DIR` + recursive glob fallback, and fix `T0` -> `NB_T0`."""
    code = code.replace("casmi26-v138-all-assets", "casmi26-v145-all-assets")
    old_wsf = (
        "        _gdir_wsf = _wsf_Path('/kaggle/input/thomasjones98/casmi26-v145-all-assets')\n"
        "        if not _gdir_wsf.exists():\n"
        "            _gdir_wsf = _wsf_Path('/kaggle/input/datasets/thomasjones98/casmi26-v145-all-assets')"
    )
    new_wsf = (
        "        _gdir_wsf = _wsf_Path(str(globals().get('_V145_GOLD_DIR') or ''))\n"
        "        if not (_gdir_wsf / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt').is_file():\n"
        "            _wsf_gh = sorted(__import__('glob').glob('/kaggle/input/**/c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt', recursive=True))\n"
        "            assert _wsf_gh, 'Missing casmi26-v145-all-assets for Weak-SF-R1Lock!'\n"
        "            _gdir_wsf = _wsf_Path(_wsf_gh[0]).parent"
    )
    if old_wsf in code:
        code = code.replace(old_wsf, new_wsf, 1)

    old_wa = (
        "    _gdir_wa = _w_Path('/kaggle/input/thomasjones98/casmi26-v145-all-assets')\n"
        "    if not _gdir_wa.exists():\n"
        "        _gdir_wa = _w_Path('/kaggle/input/datasets/thomasjones98/casmi26-v145-all-assets')"
    )
    new_wa = (
        "    _gdir_wa = _w_Path(str(globals().get('_V145_GOLD_DIR') or ''))\n"
        "    if not (_gdir_wa / 'c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt').is_file():\n"
        "        _wa_gh = sorted(__import__('glob').glob('/kaggle/input/**/c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt', recursive=True))\n"
        "        assert _wa_gh, 'Missing casmi26-v145-all-assets for Weak AN2!'\n"
        "        _gdir_wa = _w_Path(_wa_gh[0]).parent"
    )
    if old_wa in code:
        code = code.replace(old_wa, new_wa, 1)

    assert "/kaggle/input/thomasjones98/casmi26-v145-all-assets" not in code, "Hardcoded path survived!"
    code = code.replace("globals().get('T0', None)", "globals().get('NB_T0', None)")
    code = code.replace("bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))", "bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN'))")
    ast.parse(code)
    return code


def build_v145_cell_denovo_court(
    allow_r1: bool = False,
    max_mols_rerun: int = 420,
    max_budget_s: float = 840.0,
    audit_tag: str = "FINAL-AUDIT-V145B-DENOVO-COURT",
) -> str:
    """Clean cell invoking `denovo_disagreement_court_v145.run_v145_denovo_court`."""
    code = f"""# ===== Cell DeNovo-Court (v145): Ensemble-Disagreement-Gated Multi-Backbone Neural De Novo (B8+B10+B9 + 1-Edit Repair) + 5-Paradigm Court =====
try:
    import glob as _dn_g, json as _dn_j, os as _dn_o, sys as _dn_sys, traceback as _dn_tb
    from pathlib import Path as _dn_P

    _is_rr_dn = bool(_dn_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _gdir_dn = globals().get('_V145_GOLD_DIR')
    if not _gdir_dn or not _dn_P(str(_gdir_dn)).is_dir():
        _hits_dn = sorted(_dn_g.glob('/kaggle/input/**/denovo_disagreement_court_v145.py', recursive=True))
        assert _hits_dn, 'Missing denovo_disagreement_court_v145.py in casmi26-v145-all-assets!'
        _gdir_dn = str(_dn_P(_hits_dn[0]).parent)
    if _gdir_dn not in _dn_sys.path:
        _dn_sys.path.insert(0, _gdir_dn)

    _v10_kit_dn = globals().get('_V145_V10_KIT_DIR')
    if not _v10_kit_dn:
        _v10_h = sorted(_dn_g.glob('/kaggle/input/**/v10_fwdfrag_kit.py', recursive=True))
        assert _v10_h, 'Missing v10_fwdfrag_kit.py!'
        _v10_kit_dn = str(_dn_P(_v10_h[0]).parent)

    _S_dn = globals().get('_V136_CELL36_STATE') or {{}}
    _tpq_dn = _S_dn.get('test_pq') or '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _dn_P(str(_tpq_dn)).is_file():
        _tpq_dn = sorted(_dn_g.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[0]

    import denovo_disagreement_court_v145 as _dn145
    _aud_dn = _dn145.run_v145_denovo_court(
        sub_path='/kaggle/working/submission.csv',
        test_pq=str(_tpq_dn),
        assets_dir=str(_gdir_dn),
        v10_kit_dir=str(_v10_kit_dn),
        cell36_state=_S_dn,
        drfp_z=globals().get('_V132_DRFP_Z') or {{}},
        fp_bits=globals().get('_V132_FP_BITS'),
        ice_fuse=globals().get('_V134_ICE_FUSE'),
        gl_fuse=globals().get('_V134_GL_FUSE'),
        ice_pkg=globals().get('_V134_ICE_PKG'),
        gl_pkg=globals().get('_V134_GL_PKG'),
        site_dir=globals().get('_V134_SITE_DIR'),
        gl_h1n1_fn=globals().get('_V134_GL_H1N1'),
        xargs=globals().get('_V134_XARGS', ()),
        allow_r1={bool(allow_r1)},
        is_rerun=_is_rr_dn,
        nb_t0=globals().get('NB_T0', None),
        max_mols_rerun={int(max_mols_rerun)},
        max_mols_smoke=6,
        max_budget_s={float(max_budget_s):.1f},
        tag='{audit_tag}',
    )
    print('[{audit_tag}]', _dn_j.dumps(_aud_dn), flush=True)
    if not _is_rr_dn:
        assert _aud_dn.get('status') in ('applied', 'applied_zero_novel'), f'DeNovo court smoke fail: {{_aud_dn}}'
        assert _aud_dn.get('gen_mols', 0) >= 1 and len(_aud_dn.get('backbones_used') or []) >= 2, f'DeNovo backbones smoke fail: {{_aud_dn}}'
        if not {bool(allow_r1)}:
            assert _aud_dn.get('r1_changed', -1) == 0, f'R1-Lock violated in smoke: {{_aud_dn}}'
except Exception as _edn:
    import os as _dn_oe, traceback as _dn_tbe
    _dn_tbe.print_exc()
    print('[{audit_tag}] fallback unchanged:', repr(_edn)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    ast.parse(code)
    return code


def build_v145_variant(
    variant: str,
    user: str,
    slug: str,
    title: str,
    out_dir: Path,
    with_denovo: bool = False,
    allow_denovo_r1: bool = False,
) -> Path:
    nb = json.loads((SRC_BASE / "casmi26-6-scorer-fusion-analog-neighbours-12.ipynb").read_text(encoding="utf-8"))
    src_meta = json.loads((SRC_BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb.get("metadata", {}).pop("kaggle", None)

    orig_c6 = "".join(nb["cells"][6]["source"])
    assert "FROZEN_SHA256 = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'" in orig_c6 or "b85decode" in orig_c6

    parts = [
        "Clean DECA-10P (v144a=0.525 base, Untouched FROZEN c41, ZERO VT-DECA/salt-ExtLib/Tail/EXP-E)",
        "2-Seed V10-FwdFrag-CCBYNC-v2 (0s GPU, 5/5 Grand Slam)",
        "2-Seed Multi-Spec V11-IsomerCross-CCBYNC-v2 (0s GPU)",
        "5-Arch FCLC (0/150 adv FP)",
        "Fixed Cell 38 NEG Swap (5-Arch min>0.0, +0.0228 valNP150_NEG)",
        "Weak-SF-R1Lock + Weak AN2-DR+C2 @R2",
    ]
    if with_denovo:
        parts.append(
            "Ensemble-Disagreement-Gated Neural De Novo (B8+B10+B9 + 1-Edit Repair) + 5-Paradigm Court "
            + ("(Unanimous 5/5 @R1 + 4/5 @R2)" if allow_denovo_r1 else "(R1-LOCKED @R2, r1_changed=0)")
        )

    nb["cells"][0]["source"] = (
        f"# CASMI 2026 · Team Molecool bois (`{variant}`) — " + " + ".join(parts) + "\n\n"
        f"100% Enveda Host Compliant (2026-12-06 Rule: ZERO NIST / ZERO CASMI / ZERO proprietary data; `{PRIVATE_V145_DS}`, `ms=0, ds=22, TOT=24`, Cell 17 119-row NIST filter active).\n"
        "\nCredits: José Pedro Solano, dennis6886, omerfarukmerey, koushikrudra, kozykappa, yunlong, jiyuhao1213, jnliang, Saner Turhaner, n10705013, guiwuer, rishabhbafnaiiitd, panyizhouhahaha, hukumjailer, adityaraj0612, ahmedberatozer, ishankarnick, dmitriigluzdov, taeyangg4, samartalwar, bgunshui, popwenman, alexchilton, Pluskal Lab (DreaMS/MassSpecGym/MSnLib), MassBank, MS-DIAL, GNPS2.\n"
    ).splitlines(keepends=True)

    # Cell 17: 119-row NIST compliance hardening
    nb["cells"][17]["source"] = patch_cell17_nist_hardening("".join(nb["cells"][17]["source"])).splitlines(keepends=True)
    assert "TOP_NEIGHBOURS = 12" in "".join(nb["cells"][32]["source"])

    # Cell 36: Clean DECA-10P + Fixed AN2-DR+C2 + 5-Arch FCLC + Drop-In V10-v2 & V11-v2
    c36_code = build_v145_cell36_v10v2_v11v2(enable_5flc=True)
    z_c36 = base64.b64encode(zlib.compress(c36_code.encode("utf-8"), 9)).decode("ascii")
    nb["cells"][36]["source"] = (
        f"# Cell 36: {variant} V10-v2 + V11-v2 + FIXED AN2-DR+C2 DualPol + DECA-10P + 5-Arch FCLC\n"
        + "import base64 as _b64, zlib as _zl\n"
        + f"exec(compile(_zl.decompress(_b64.b64decode('{z_c36}')).decode('utf-8'), 'cell36_{variant}', 'exec'), globals())\n"
    ).splitlines(keepends=True)

    # Post-STRAT inserts starting at index 39
    insert_pos = 39
    # 1. Fixed Cell 38 NEG Swap (v145 Champion: 5-arch min > 0.00 with raw 0.78*GL-NEG + 0.22*ICE-NEG!)
    c_swap = build_v145_cell_neg5_swap(min_margin=0.00, cap=15, lib_guard=0.825, audit_tag=f"AUDIT-{variant.upper()}-NEG5-SWAP")
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_swap.splitlines(keepends=True)})
    insert_pos += 1

    # 2. Weak-SF-R1Lock (with v145 asset path + fixed NB_T0!)
    c_wsf = patch_v145_asset_paths_and_nbt0(
        build_v144b_cell_weak_sf_r1lock(w_dr=0.45, w_c2=0.45, w_icp=0.35, w_dr6=0.30, audit_tag=f"AUDIT-{variant.upper()}-WEAK-SF-R1LOCK")
    )
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wsf.splitlines(keepends=True)})
    insert_pos += 1

    # 3. Weak Max25 AN2-DR+C2 @R2 (with v145 asset path!)
    c_wa = patch_v145_asset_paths_and_nbt0(
        build_v142_cell40b_weak_an2_drc2(w_lgb=0.10, w_dr=1.00, w_c2=1.00, lgb_min=-1.5, z_thr=0.25, audit_tag=f"AUDIT-{variant.upper()}-WEAK-AN2-DRC2")
    )
    nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_wa.splitlines(keepends=True)})
    insert_pos += 1

    # 4. Optional Pure 1-Var Ensemble-Disagreement-Gated Multi-Backbone Neural De Novo + 5-Paradigm Court!
    if with_denovo:
        c_dn = build_v145_cell_denovo_court(
            allow_r1=allow_denovo_r1,
            max_mols_rerun=420,
            max_budget_s=840.0,
            audit_tag=f"FINAL-AUDIT-{variant.upper()}-DENOVO-COURT",
        )
        nb["cells"].insert(insert_pos, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c_dn.splitlines(keepends=True)})
        insert_pos += 1

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # HARD SAFETY ASSERTS — ZERO REGRESSIONS POSSIBLE!
    code_txt = "\n".join("".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "ccbync_novel_extlib" not in code_txt and "ccbync_extlib_match_helper" not in code_txt, "FORBIDDEN salt-extlib!"
    assert "dreams_r1lock_tail_helper" not in code_txt, "FORBIDDEN Cell 40 tail!"
    assert "ice_pkg_v139c_ov" not in code_txt and "gl_pkg_v139c_ov" not in code_txt, "FORBIDDEN Pre-STRAT FROZEN edit!"
    assert "casmi26-v138-all-assets" not in code_txt, "Stale v138 dataset reference found!"
    assert "v144_drfp_z.npz" not in code_txt and "VT-DECA" not in code_txt, "FORBIDDEN VT-DECA / VT Stage-1 blend!"
    assert "_expe_regio_v142" not in code_txt, "FORBIDDEN single-model EXP E!"
    assert "".join(nb["cells"][6]["source"]) == orig_c6, "Cell 6 FROZEN_B64 modified!"

    drop_ds = {"jnliang/casmi26-scorer-v9-fwdfrag", "jnliang/casmi26-scorer-v7-crossphys", "jnliang/casmi26-scorer-v7-xinst", "sanpier/catalogue-experiment-saner"}
    ds = [d for d in src_meta["dataset_sources"] if d not in drop_ds]
    for add_d in ("n10705013/casmi26-align-train-inputs-1014", "n10705013/casmi26-align-weights-1011", PRIVATE_V145_DS):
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
    print(f"BUILT CLEAN [{variant:6s}]: {meta['id']:46s} | cells={len(nb['cells'])} ({n_code} code, 0 AST) | {sz_kb:.1f}KB | ms=0 ds={len(ds)} tot={tot} | C6=UNTOUCHED")
    return nb_path


def main():
    build_v145_variant(
        "v145a", "thomasjones98", "casmi26-v145a-v10v11-neg5-ms0", "CASMI26 v145a V10V11 NEG5 ms0",
        SCR / "tj_push_v145a_v10v11_neg5_ms0",
        with_denovo=False, allow_denovo_r1=False,
    )
    build_v145_variant(
        "v145b", "johnnyhyland", "casmi26-v145b-denovo-r2-ms0", "CASMI26 v145b DeNovo R2 ms0",
        SCR / "jh_push_v145b_denovo_r2_ms0",
        with_denovo=True, allow_denovo_r1=False,
    )
    build_v145_variant(
        "v145c", "thomasjones98", "casmi26-v145c-denovo-r1-ms0", "CASMI26 v145c DeNovo R1 ms0",
        SCR / "tj_push_v145c_denovo_r1_ms0",
        with_denovo=True, allow_denovo_r1=True,
    )


if __name__ == "__main__":
    main()
