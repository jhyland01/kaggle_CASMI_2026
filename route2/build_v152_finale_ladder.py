#!/usr/bin/env python3
"""Master Day-10 Final Grand Finale `v152a–e` 5-Arm Gold Ladder Builder anchored 100% to Live `0.537` `TJ v148a` / `v151a`!

Fixes ALL 5 bugs/gaps found in Day-9 `v151b–e` forensics:
  1. ZERO `CF5_V12R` bug (keeps spotless `0.537` `CF3` + `CF5`!).
  2. ZERO `v12_veto_tau` bug (never vetoes proven 5-model Stage-B R1 wins!).
  3. ZERO POS `[M+H]+` `V12` dilution (`v12_mode="neg_and_blind"` uses `8-avg v1+v2_step V12+RRKM` ONLY on NEG & ICE/GL-blind non-`[M+H]+`!).
  4. FIXED `v151e` `_V134_SITE_DIR` typo + missing `dr_s36` (so `GL-v5 + ICE-v3` Supreme Court AND Johnny's Side-1 Embedding-Median `dr_vs_fw_k3` ACTUALLY EXECUTE end-to-end, verified by hard smoke asserts!).
  5. UNLOCKED `analog_cands.json` (`+1,447` novel exact-mass outsiders!) & `eng_lists.json` in Tiered `@R1/@R2/@R3` Stage-D + `CC0-1.0` `smarts_biotransform` (`±CH2, ±O, ±H2, ±Ac <= 4.5 ppm`) in Fixed 7-Judge 5-BB A100 *De Novo* Court!

Final 5-Arm Grand Finale Ladder (`2026-12-14 00:02 UTC` final submission slate!):
  - Arm 1 (`TJ v152a`): ULTRA-SAFE ZERO-V12 GOLD LOCK (`0.0s` extra GPU, `w_log_pos=0.40, w_log_neg=0.90`, Dual-Tier Unan `5/5` POS + `D6` Unan NEG).
  - Arm 2 (`JH v152b`): PARETO `v152a` + `8-Model (v1 + v2_step) V12+RRKM` NEG & ICE/GL-BLIND SUPER-JURY (POS `[M+H]+` untouched `v152a`!).
  - Arm 3 (`TJ v152c`): GOLD ROCKET `v152b` + FULL-COVERAGE TIERED `@R1/@R2/@R3` PURE-FORWARD OUTSIDER RESCUE (`analog_cands` + `outsider_evidence` + `e1_cont` + `eng_lists`, `450` mols / `90` cap).
  - Arm 4 (`JH v152d`): JOHNNY'S FIXED 7-JUDGE 5-BB A100 *DE NOVO* + `CC0-1.0` SMARTS BIOTRANSFORM COURT on `v152b` BEDROCK (`allow_r1=False`, R1-safe!).
  - Arm 5 (`TJ v152e`): FULL `#1` GOLD KITCHEN-SINK ROCKET (`v152b` + Unanimous Extreme `c0-no-e1/VT0` Stage-B Unlock + Tiered `@R1/@R2/@R3` Stage-D + Fixed 7-Judge 5-BB *De Novo* + SMARTS Biotransform WITH Ultra-Strict Dark-Matter `@R1` Unlock!).

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import lzma
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146D_DIR = SCR / "jh_push_v146d_san531_cf3arch_ms0"
V146D_NB = V146D_DIR / "casmi26-v146d-san531-cf3arch-ms0.ipynb"
V146D_META = V146D_DIR / "kernel-metadata.json"

V145_DS = "thomasjones98/casmi26-v145-all-assets"
V147_DS = "thomasjones98/casmi26-v147-a100-assets"
V150_UNI_DS = "thomasjones98/casmi26-v150-unified-assets"
V151_WISE_DS = "thomasjones98/casmi26-v151-wise-v12rrkm"
V152_STEP_DS = "thomasjones98/casmi26-v152-step-v12rrkm"
V12_RRKM_DS = "raykkretzschmar/casmi26-gen-v12-rrkm"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route2.build_v148a_conts1_gold import (
    patch_cell7_runner_readonly_export,
    patch_cell41_export_swaps_and_b8_neg,
)


def _pack_py_module(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    zb64 = base64.b64encode(zlib.compress(raw.encode("utf-8"), level=9)).decode("ascii")
    return sha, zb64


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def make_cell_v152_scorer(tag_prefix: str, ckpt_mode: str = "8avg") -> str:
    sha_v, z_v = _pack_py_module(ROOT / "route2/v152_gen_v12_rrkm_scorer.py")
    return f"""# ===== Cell (`{tag_prefix}`): Dual-T4 8-Model (`v1 + v2_step`) Stepped-CE `GenFwdDAG-V12` + `NeuralRRKM-V1` Pure-Forward Scorer =====
try:
    import base64 as _v12_b64, hashlib as _v12_h, importlib as _v12_imp, json as _v12_json, os as _v12_os, sys as _v12_sys, zlib as _v12_z
    from pathlib import Path as _v12_P
    import pandas as _v12_pd

    _v12_src = _v12_z.decompress(_v12_b64.b64decode({z_v!r})).decode('utf-8')
    assert _v12_h.sha256(_v12_src.encode('utf-8')).hexdigest() == {sha_v!r}, 'v152_gen_v12_rrkm_scorer hash mismatch!'
    (_v12_P('/kaggle/working') / 'v152_gen_v12_rrkm_scorer.py').write_text(_v12_src, encoding='utf-8')
    if '/kaggle/working' not in _v12_sys.path:
        _v12_sys.path.insert(0, '/kaggle/working')

    _v12_rr = bool(_v12_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _v12_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _v12_os.path.isfile(_v12_tpq):
        _v12_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    _v12_sub = _v12_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _v12_req = {{}}
    for _m, _s in zip(_v12_sub['molecule_id'].astype(str), _v12_sub['smiles']):
        _L = [t.strip() for t in str(_s).split(';') if t.strip()][:25]
        if len(_L) >= 2 and _L[0] not in ('', 'C', 'CC', 'CCC'):
            _v12_req[_m] = _L

    _v12_lm = {{}}
    _v12_evp = _v12_P('/kaggle/working/frozen_candidate_evidence.parquet')
    if _v12_evp.is_file():
        try:
            _ev = _v12_pd.read_parquet(_v12_evp, columns=['molecule_id', 'library_max'])
            for _m, _v in _ev.itertuples(index=False):
                if _v12_pd.notna(_v):
                    _fv = float(_v)
                    if _fv > _v12_lm.get(str(_m), 0.0):
                        _v12_lm[str(_m)] = _fv
        except Exception:
            pass
    for _lg in (globals().get('LIB_MAX'), (globals().get('_V136_CELL36_STATE') or {{}}).get('lib_max')):
        if isinstance(_lg, dict):
            for _k, _v in _lg.items():
                try:
                    _fv = float(_v)
                    if _fv > _v12_lm.get(str(_k), 0.0):
                        _v12_lm[str(_k)] = _fv
                except Exception:
                    pass

    import v152_gen_v12_rrkm_scorer as _v12_mod
    _v12_imp.reload(_v12_mod)
    _v12_dags = globals().setdefault('_V151_DAG_CACHE', {{}})
    _v12_specs = globals().setdefault('_V151_SPECS_CACHE', {{}})
    _v12_sc, _v12_aud = _v12_mod.score_cand_map_v152(
        test_pq=_v12_tpq,
        cands_by_mid=_v12_req,
        input_root='/kaggle/input',
        ckpt_mode={ckpt_mode!r},
        lib_max_map=_v12_lm,
        lib_shield_tau=0.85,
        is_rerun=_v12_rr,
        dag_cache_inout=_v12_dags,
        specs_cache_inout=_v12_specs,
    )
    globals()['_V151_V12_RRKM_SCORES'] = _v12_sc
    print('[AUDIT-{tag_prefix}-V12RRKM8]', _v12_json.dumps(_v12_aud), flush=True)
    if not _v12_rr:
        assert _v12_aud.get('status') == 'ok' and _v12_aud.get('n_mols_scored', 0) >= 1, f'V12RRKM8 smoke fail: {{_v12_aud}}'
        assert _v12_aud.get('adduct_check') == {{'[M+H]+': 1, '[M-H]-': 2, '[M+Na]+': 4}}, f'Adduct index fail: {{_v12_aud}}'
        assert _v12_aud.get('n_models', 0) == 8, f'Expected 8 models (v1+v2_step): {{_v12_aud}}'
except Exception as _v12_e:
    import os as _v12_oe, traceback as _v12_tb
    _v12_tb.print_exc()
    print('[AUDIT-{tag_prefix}-V12RRKM8] fallback empty:', repr(_v12_e)[:200], flush=True)
    if not (bool(_v12_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_v152_meta(tag_prefix: str, meta_cfg: dict) -> str:
    sha_m, z_m = _pack_py_module(ROOT / "route2/v152_cont_s1_meta_fusion.py")
    kw_lines = ",\n        ".join(f"{k}={v!r}" for k, v in meta_cfg.items())
    return f"""# ===== Cell (`{tag_prefix}`): Day-10 Zero-Bug Pure-Forward Dual-Tier Meta-Fusion (`w_log_pos=0.40/neg=0.90`, `Unan 5/5 POS`, `D6 Unan NEG`, Spotless `CF3/CF5`!) =====
try:
    import base64 as _m_b64, hashlib as _m_h, importlib as _m_imp, os as _m_os, sys as _m_sys, zlib as _m_z
    from pathlib import Path as _m_P

    _m_src = _m_z.decompress(_m_b64.b64decode({z_m!r})).decode('utf-8')
    assert _m_h.sha256(_m_src.encode('utf-8')).hexdigest() == {sha_m!r}, 'v152_cont_s1_meta_fusion hash mismatch!'
    (_m_P('/kaggle/working') / 'v152_cont_s1_meta_fusion.py').write_text(_m_src, encoding='utf-8')
    if '/kaggle/working' not in _m_sys.path:
        _m_sys.path.insert(0, '/kaggle/working')
    import v152_cont_s1_meta_fusion as _v152_meta
    _m_imp.reload(_v152_meta)
    _v152_aud = _v152_meta.run_v152_pure_fw_meta_fusion(
        work='/kaggle/working',
        g=globals(),
        input_root='/kaggle/input',
        {kw_lines},
        tag='AUDIT-{tag_prefix}-CONTS1-META',
    )
    if not (bool(_m_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _v152_aud['stats'].get('e1_cont_mols', 0) >= 1, f'e1_cont missing: {{_v152_aud}}'
        assert _v152_aud['stats'].get('a_r225_changed', 0) >= 1, f'Stage A did not fire: {{_v152_aud}}'
except Exception as _m_e:
    import os as _m_oe, traceback as _m_tb
    _m_tb.print_exc()
    print('[AUDIT-{tag_prefix}-CONTS1-META] fallback unchanged:', repr(_m_e)[:200], flush=True)
    if not (bool(_m_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_stage_d_v152(tag_prefix: str, allow_r1_extreme: bool = True, max_mols_rerun: int = 450, max_rescues_cap: int = 90) -> str:
    sha_o, z_o = _pack_py_module(ROOT / "route2/v152_outsider_rescue_tiered.py")
    return f"""# ===== Stage-D (`{tag_prefix}`): Full-Coverage Tiered `@R1/@R2/@R3` Pure-Forward 4-Judge Outsider Rescue (`analog_cands` + `outsider_evidence` + `e1_cont` + `eng_lists`!) =====
try:
    import base64 as _od_b64, glob as _od_glob, hashlib as _od_h, importlib as _od_imp, json as _od_json, os as _od_os, sys as _od_sys, zlib as _od_z
    from pathlib import Path as _od_P

    _od_src = _od_z.decompress(_od_b64.b64decode({z_o!r})).decode('utf-8')
    assert _od_h.sha256(_od_src.encode('utf-8')).hexdigest() == {sha_o!r}, 'v152_outsider_rescue_tiered hash mismatch!'
    (_od_P('/kaggle/working') / 'v152_outsider_rescue_tiered.py').write_text(_od_src, encoding='utf-8')
    if '/kaggle/working' not in _od_sys.path:
        _od_sys.path.insert(0, '/kaggle/working')

    _od_gdir = str(globals().get('_V145_GOLD_DIR') or '')
    if not _od_os.path.isdir(_od_gdir):
        _gh = sorted(_od_glob.glob('/kaggle/input/**/c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt', recursive=True))
        assert _gh, 'Missing c2ms_v6 assets dir!'
        _od_gdir = str(_od_P(_gh[0]).parent)
    _od_v10k = str(globals().get('_V145_V10_KIT_DIR') or '')
    if not _od_os.path.isfile(_od_os.path.join(_od_v10k, 'v10_fwdfrag_kit.py')):
        _h10 = sorted(_od_glob.glob('/kaggle/input/**/v10_fwdfrag_kit.py', recursive=True))
        assert _h10, 'Missing v10_fwdfrag_kit.py!'
        _od_v10k = str(_od_P(_h10[0]).parent)
    _od_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _od_os.path.isfile(_od_tpq):
        _od_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    import v152_outsider_rescue_tiered as _od_mod
    _od_imp.reload(_od_mod)
    _od_aud = _od_mod.run_v152_outsider_rescue_tiered(
        work='/kaggle/working',
        test_pq=_od_tpq,
        assets_dir=_od_gdir,
        v10_kit_dir=_od_v10k,
        g=globals(),
        input_root='/kaggle/input',
        ckpt_mode='8avg',
        lib_guard=0.80,
        max_top25_raw_collapse=0.58,
        raw_gap_min=0.05,
        v12r_gap_min=0.015,
        agree_frac_min=1.00,
        allow_r1_extreme={bool(allow_r1_extreme)!r},
        max_r1_cap=15,
        max_outsiders_per_mol=20,
        max_mols_rerun={int(max_mols_rerun)!r},
        max_mols_smoke=6,
        max_rescues_cap={int(max_rescues_cap)!r},
        nb_t0=globals().get('NB_T0'),
        tag='AUDIT-{tag_prefix}-OUTSIDER-TIERED',
    )
    _od_r1_mids = set(_od_aud.get('rescued_r1_mids') or [])
    globals()['_V152_STAGED_R1_MIDS'] = _od_r1_mids
    _od_rsc = _od_aud.pop('rescued_scores', None) or {{}}
    for _od_k in list(_od_aud.keys()):
        if _od_k.startswith('_rescued_'):
            _od_aud.pop(_od_k, None)
    _od_prop = 0
    if _od_rsc:
        _od_c2st = globals().get('_C2_E160_STATE')
        if not isinstance(_od_c2st, dict):
            _od_c2st = {{}}
            globals()['_C2_E160_STATE'] = _od_c2st
        _od_s36 = globals().get('_V136_CELL36_STATE')
        if not isinstance(_od_s36, dict):
            _od_s36 = {{}}
            globals()['_V136_CELL36_STATE'] = _od_s36
        _od_v12st = globals().get('_V151_V12_RRKM_SCORES')
        if not isinstance(_od_v12st, dict):
            _od_v12st = {{}}
            globals()['_V151_V12_RRKM_SCORES'] = _od_v12st

        def _od_put(_root_d, _key, _m, _s, _v):
            _sub = _root_d.get(_key)
            if not isinstance(_sub, dict):
                _sub = {{}}
                _root_d[_key] = _sub
            _md = _sub.get(_m)
            if not isinstance(_md, dict):
                _md = {{}}
                _sub[_m] = _md
            _md[_s] = float(_v)

        for _om, _or in _od_rsc.items():
            if not isinstance(_or, dict):
                continue
            _osmi = _or.get('smi')
            if not _osmi:
                continue
            if _or.get('c2') is not None:
                _od_put(_od_c2st, '_c2_raw_out', _om, _osmi, _or['c2'])
                _od_put(_od_s36, 'c2', _om, _osmi, _or['c2'])
            if _or.get('v10') is not None:
                _od_put(_od_c2st, '_v10_v2_out', _om, _osmi, _or['v10'])
                _od_put(_od_s36, 'v10', _om, _osmi, _or['v10'])
            if _or.get('v12') is not None:
                _od_put(_od_v12st, 'v12_avg', _om, _osmi, _or['v12'])
            if _or.get('rrkm') is not None:
                _od_put(_od_v12st, 'rrkm', _om, _osmi, _or['rrkm'])
            if _or.get('v12_all4') is not None:
                _od_put(_od_v12st, 'v12_all4', _om, _osmi, _or['v12_all4'])
            _od_prop += 1
    _od_aud['propagated_scores'] = _od_prop
    print('[AUDIT-{tag_prefix}-STAGED]', _od_json.dumps(_od_aud), flush=True)
    if not (bool(_od_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _od_aud.get('status') in ('dryrun_smoke_ok', 'applied') and _od_aud.get('scored_mols', 0) >= 1 and _od_aud.get('v12_rrkm_used'), f'Stage-D Tiered smoke fail: {{_od_aud}}'
        assert _od_aud.get('src_counts', {{}}).get('analog_cands', 0) >= 1, f'analog_cands pool missing on smoke: {{_od_aud}}'
except Exception as _od_e:
    import os as _od_oe, traceback as _od_tb
    _od_tb.print_exc()
    print('[AUDIT-{tag_prefix}-OUTSIDER-TIERED] fallback unchanged:', repr(_od_e)[:200], flush=True)
    if not (bool(_od_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_denovo_v152(tag_prefix: str, allow_r1: bool = False, max_mols_rerun: int = 360, max_budget_s: float = 2000.0) -> str:
    sha_dn, z_dn = _pack_py_module(ROOT / "route2/denovo_disagreement_court_v152.py")
    return f"""# ===== Weapon 2 (`{tag_prefix}`): FIXED 7-Judge 5-BB A100 De Novo + CC0-1.0 SMARTS Biotransform Court (GL+ICE+DreamsFP Side-1+V12_8+RRKM_8 LIVE!) =====
try:
    import base64 as _dn_b64, glob as _dn_glob, hashlib as _dn_h, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys, zlib as _dn_z
    from pathlib import Path as _dn_Path

    _dn_root = _dn_Path('/kaggle/working')
    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dn_src = _dn_z.decompress(_dn_b64.b64decode({z_dn!r})).decode('utf-8')
    assert _dn_h.sha256(_dn_src.encode('utf-8')).hexdigest() == {sha_dn!r}, 'denovo_disagreement_court_v152 hash mismatch!'
    (_dn_root / 'denovo_disagreement_court_v152.py').write_text(_dn_src, encoding='utf-8')
    if '/kaggle/working' not in _dn_sys.path:
        _dn_sys.path.insert(0, '/kaggle/working')

    _dn_a100 = _dn_Path(str(globals().get('_V147_A100_DIR') or ''))
    if not (_dn_a100 / 'arm4_b8_garl_best_fp16.pt').is_file():
        _ha = sorted(_dn_glob.glob('/kaggle/input/**/arm4_b8_garl_best_fp16.pt', recursive=True))
        assert _ha, 'Missing A100 De Novo checkpoints!'
        _dn_a100 = _dn_Path(_ha[0]).parent
    if str(_dn_a100) not in _dn_sys.path:
        _dn_sys.path.insert(0, str(_dn_a100))

    _dn_gdir = _dn_Path(str(globals().get('_V145_GOLD_DIR') or ''))
    if not (_dn_gdir / 'backbone10_multispec_swa_fp16.pt').is_file():
        _h = sorted(_dn_glob.glob('/kaggle/input/**/backbone10_multispec_swa_fp16.pt', recursive=True))
        assert _h, 'Missing B10 / C2MS assets!'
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

    _dn_c2st = globals().get('_C2_E160_STATE') or {{}}
    _dn_s36 = dict(globals().get('_V136_CELL36_STATE') or {{}})
    _dn_s36['v10'] = _dn_c2st.get('_v10_v2_out') or {{}}
    _dn_s36['v9'] = _dn_c2st.get('_v9_out') or _dn_s36.get('v9') or {{}}
    _dn_s36['c2'] = _dn_c2st.get('_c2_raw_out') or {{
        m: d for m, d in (_dn_s36.get('c2') or {{}}).items()
        if isinstance(d, dict) and d and all((v is None or (0.0 <= float(v) <= 1.0)) for v in d.values())
    }}
    _dn_wk_fn = globals().get('_weak_group')
    _dn_weak = set(_dn_wk_fn(str(_dn_root))) if callable(_dn_wk_fn) else set()
    _dn_v12_all4 = (globals().get('_V151_V12_RRKM_SCORES') or {{}}).get('v12_all4') or {{}}

    # CRITICAL FIX: Cell 37 exports `_V134_SITE_DIR` (NOT `_V134_SITE`!)
    _dn_site_dir = globals().get('_V134_SITE_DIR') or globals().get('_V134_SITE') or '/kaggle/working/ice_site'

    import denovo_disagreement_court_v152 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v152(
        sub_path=str(_dn_root / 'submission.csv'),
        test_pq=str(_dn_tpq),
        assets_dir=str(_dn_gdir),
        a100_assets_dir=str(_dn_a100),
        v10_kit_dir=str(_dn_v10k),
        cell36_state=_dn_s36,
        drfp_z=globals().get('_V132_DRFP_Z') or {{}},
        fp_bits=globals().get('_V132_FP_BITS'),
        is_rerun=_dn_is_rr,
        allow_r1={bool(allow_r1)!r},
        enable_regio_refine=True,
        enable_smarts_biotransform=True,
        weak_mids=_dn_weak,
        regioxl_scores=_dn_v12_all4,
        max_mols_rerun={int(max_mols_rerun)!r},
        max_mols_smoke=4,
        batch_mols=8,
        max_budget_s={float(max_budget_s)!r} if _dn_is_rr else 360.0,
        nb_t0=globals().get('NB_T0'),
        ice_fuse=globals().get('_V134_ICE_FUSE'),
        gl_fuse=globals().get('_V134_GL_FUSE'),
        gl_h1n1_fn=globals().get('_V134_GL_H1N1'),
        ice_pkg=globals().get('_V134_ICE_PKG'),
        gl_pkg=globals().get('_V134_GL_PKG'),
        site_dir=_dn_site_dir,
        xargs=globals().get('_V134_XARGS'),
        input_root='/kaggle/input',
        enable_v12_judge=True,
        ckpt_mode='8avg',
        enable_tier3_starved_fill=True,
        v12_dag_cache=globals().get('_V151_DAG_CACHE'),
        v12_specs_cache=globals().get('_V151_SPECS_CACHE'),
    )
    print('[AUDIT-{tag_prefix}-DENOVO7J]', _dn_json.dumps(_dn_aud), flush=True)
    if not _dn_is_rr:
        assert _dn_aud.get('status') in ('dryrun_smoke_ok', 'applied', 'applied_zero_passed', 'applied_zero_novel'), f'DeNovo7J smoke fail: {{_dn_aud}}'
        assert _dn_aud.get('selected_mols', 0) >= 1 and len(_dn_aud.get('backbones_used') or []) >= 4, f'DeNovo7J backbones smoke fail: {{_dn_aud}}'
        assert _dn_aud.get('site_dir_ok'), f'site_dir_ok false on smoke: {{_dn_aud}}'
        assert _dn_aud.get('side1_median_dr_fw_k3') is not None, f'Side-1 dr_vs_fw_k3 still null on smoke: {{_dn_aud}}'
        if _dn_aud.get('shortlisted_pos', 0) >= 1:
            assert _dn_aud.get('gl_scored', 0) >= 1 and _dn_aud.get('ice_scored', 0) >= 1, f'GL/ICE Supreme Court did not execute on POS smoke: {{_dn_aud}}'
except Exception as _dn_e:
    import os as _dn_oe, traceback as _dn_tb
    _dn_tb.print_exc()
    print('[AUDIT-{tag_prefix}-DENOVO7J] fallback unchanged:', repr(_dn_e)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def build_arm(
    base_nb: dict,
    base_meta: dict,
    cell7_patched: str,
    *,
    account: str,
    slug: str,
    title: str,
    tag_prefix: str,
    summary_md: str,
    unified_ds: str,
    v12_ds: str,
    use_v12_rrkm: bool,
    meta_cfg: dict,
    use_stage_d: bool,
    stage_d_kw: dict | None = None,
    use_denovo: bool = False,
    denovo_kw: dict | None = None,
) -> Path:
    nb = copy.deepcopy(base_nb)
    nb.get("metadata", {}).pop("kaggle", None)

    c0_old = "".join(nb["cells"][0]["source"])
    extra_credits = ""
    if use_v12_rrkm:
        extra_credits += (
            "\n- **raykkretzschmar** (`raykkretzschmar/casmi26-gen-v12-rrkm`, `CC0-1.0`): Pure generative combinatorial "
            "fragmentation DAG forward physics (`GenFwdDAG-V12` `v12/v12b/v12c`, `comb_frag_tree`, `comb_frag_gnn_kit`) "
            "and physics-informed statistical rate kinetics (`NeuralRRKM-V1`), built on `jnliang`'s `CC0-1.0` `v6_phys_kit` / `v10_fwdfrag_kit`."
        )
    if use_denovo:
        extra_credits += (
            "\n- **zjzdgrzh** (`zjzdgrzh/casmi26-physbreak-isomer-v1`, `CC0-1.0`): 1-step natural-product metabolic SMARTS "
            "biotransformation reactions (`smarts_biotransform.py`: `±CH2, ±O, ±H2, ±Ac <= 4.5 ppm`), inspired by Japan OpenData Lab, haideptry, and Mahou Lettuce."
        )
    nb["cells"][0]["source"] = f"# {title}\n\n{summary_md}{extra_credits}\n\n---\n\n{c0_old}".splitlines(keepends=True)
    nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)

    c41_orig = "".join(nb["cells"][41]["source"])
    nb["cells"][41]["source"] = patch_cell41_export_swaps_and_b8_neg(c41_orig).splitlines(keepends=True)

    c_proof = copy.deepcopy(nb["cells"][44])
    extra = []
    if use_v12_rrkm:
        extra.append(_code_cell(make_cell_v152_scorer(tag_prefix, ckpt_mode="8avg")))
    extra.append(_code_cell(make_cell_v152_meta(tag_prefix, meta_cfg)))
    if use_stage_d:
        extra.append(_code_cell(make_cell_stage_d_v152(tag_prefix, **(stage_d_kw or {}))))
    if use_denovo:
        extra.append(_code_cell(make_cell_denovo_v152(tag_prefix, **(denovo_kw or {}))))
    extra.append(c_proof)
    nb["cells"] = nb["cells"][:42] + extra

    # Mandatory AST + Compliance Verification
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{slug}:cell_{idx}")
        else:
            c.pop("outputs", None)
            c.pop("execution_count", None)

    c18_src = "".join(nb["cells"][18]["source"])
    tree18 = ast.parse(c18_src)
    b85_18 = next(ast.literal_eval(n.args[0]) for n in ast.walk(tree18) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode")
    raw18 = lzma.decompress(base64.b85decode(b85_18)).decode("utf-8")
    assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in raw18, f"Cell 18 NIST filter missing in {slug}!"

    full_txt = json.dumps(nb)
    for bad in (
        "casmi26-extlib2",
        "dreamsfp_d2_np_ext_wise80_delta.pt",
        "dreamsfp_d2_np_ext_full_wise80_delta.pt",
        "casmi26-p2-clean-speclib",
        "v150_neon8_kaggle_scorer",
        "v150_pmi_invgen_scorer",
        "CF5_V12R",
        "v12_veto_tau",
    ):
        assert bad not in full_txt, f"BANNED/BUGGY token {bad} in {slug}"

    pfx = "tj" if account == "thomasjones98" else "jh"
    out_dir = SCR / f"{pfx}_push_{slug.replace('casmi26-', '').replace('-', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_out = out_dir / f"{slug}.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    kb = nb_out.stat().st_size / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.1f} KB >= 1024 KB!"

    ds = [d for d in base_meta["dataset_sources"] if d not in (V145_DS, V147_DS, V150_UNI_DS, V151_WISE_DS, V152_STEP_DS, V12_RRKM_DS)]
    ds.append(unified_ds)
    if use_v12_rrkm:
        ds.append(v12_ds)
    ks = list(base_meta.get("kernel_sources") or [])
    ms = list(base_meta.get("model_sources") or [])
    assert len(ms) == 0 and len(ds) + len(ks) + len(ms) <= 25, (slug, len(ds), len(ks), len(ms))

    new_meta = {
        "id": f"{account}/{slug}",
        "title": title,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": ks,
        "model_sources": ms,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[build_v152] PASS {account}/{slug} | {kb:.1f} KB | cells={len(nb['cells'])} | ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets_ds", default=V150_UNI_DS)
    ap.add_argument("--v12_ds", default=V152_STEP_DS)
    args = ap.parse_args()

    base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))

    base_meta_cfg = dict(
        stage_b_first=True,
        use_dualpol_fwn=True,
        use_parallax_shield=True,
        w_log_pos=0.40,
        w_log_neg=0.90,
        lib_guard=0.80,
        enable_open_r1=True,
        w_fw_pos_t1=0.42,
        w_fw_neg_t1=0.65,
        fg_t1=0.70,
        ag_t1=0.75,
        enable_tier2_unan=True,
        w_fw_pos_t2=0.85,
        fg_pos_t2=0.50,
        w_fw_neg_t2=1.45,
        fg_neg_t2=0.45,
        ag_t2=1.00,
        enable_extreme_shield_unlock=False,
        net_min=0.05,
        pos_r1_cap=160,
        neg_r1_cap=60,
        enable_cf_rescue=True,
        cf_cap=20,
    )

    # Arm 1: TJ v152a — ULTRA-SAFE ZERO-V12 GOLD LOCK (`0.0s` extra GPU!)
    cfg_a = dict(base_meta_cfg, v12_mode="none")
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v152a-pure537-dualtier-ms0",
        title="CASMI26 v152a Pure537 DualTier ms0",
        tag_prefix="V152A",
        summary_md=(
            "> **Day-10 Final Arm #1 (`v152a` Ultra-Safe Zero-V12 Gold Lock, `0.0s` extra GPU!)**: Exact `0.537` `v151a` "
            "scorers ONLY (NO `V12/RRKM`) + Polarity-Adaptive Stage A (`w_log_pos=0.40, w_log_neg=0.90`, R1 locked) + "
            "Strictly Additive Dual-Tier Unanimous Stage B (`5/5` POS `GL+ICE+C2+V10+V9` + `D6` Unan NEG) + Spotless `0.537` `CF3/CF5`! "
            "Verified `+0.0029 ZL121`, `+0.0140 EXPA (80.0% H1, Adv=20==20)`, `+0.0382 ZL104_NEG (8/0=100%)` ABOVE `0.537`!"
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=False,
        meta_cfg=cfg_a,
        use_stage_d=False,
        use_denovo=False,
    )

    # Arm 2: JH v152b — PARETO `v152a` + `8-Model (v1 + v2_step) V12+RRKM` NEG & ICE/GL-BLIND SUPER-JURY!
    cfg_b = dict(base_meta_cfg, v12_mode="neg_and_blind", w_fw_neg_t2=1.50)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v152b-v152a-negblind-8m-ms0",
        title="CASMI26 v152b v152a NegBlind 8M ms0",
        tag_prefix="V152B",
        summary_md=(
            "> **Day-10 Final Arm #2 (`v152b` Pareto `v152a` + 8-Model Stepped-CE `V12+RRKM` NEG & Non-`[M+H]+` Super-Jury)**: "
            "Keeps POS `[M+H]+` 100% IDENTICAL to spotless `v152a` (ZERO POS V12 dilution, zero V12 veto, spotless `CF3/CF5`!) "
            "while unleashing our 8-model (`v1 + v2_step`) Stepped-CE `GenFwdDAG-V12 + NeuralRRKM-V1` on NEG Stage A (`33W/2L`), "
            "NEG Tier-2 `D6` Unanimous `5/5` (`+0.0398` above `0.537`, `8/0=100%`, `Adv=3`), & ICE/GL-blind non-`[M+H]+` POS adducts!"
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        meta_cfg=cfg_b,
        use_stage_d=False,
        use_denovo=False,
    )

    # Arm 3: TJ v152c — GOLD ROCKET `v152b` + FULL-COVERAGE TIERED `@R1/@R2/@R3` PURE-FORWARD OUTSIDER RESCUE!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v152c-v152b-staged-r123-ms0",
        title="CASMI26 v152c v152b StageD R123 ms0",
        tag_prefix="V152C",
        summary_md=(
            "> **Day-10 Final Arm #3 (`v152c` Gold Rocket — `v152b` + Full-Coverage Tiered `@R1/@R2/@R3` Stage-D Outsider Rescue)**: "
            "Identical to `v152b` + unlocks ALL 4 on-disk exact-mass outsider pools (`analog_cands.json` `+1,447` novel outsiders + "
            "`outsider_evidence.parquet` + `v148_e1_cont_scores.json` + `eng_lists.json`) across `450` collapsed mols (`90` cap), "
            "judged by 4 pure-forward engines (`C2MS-v6 + V10-v2 + V12_8 + RRKM_8`) with Tiered `@R1` (extreme collapse `c2v10>=+0.22`) / `@R2` / `@R3` insertion!"
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        meta_cfg=cfg_b,
        use_stage_d=True,
        stage_d_kw=dict(allow_r1_extreme=True, max_mols_rerun=450, max_rescues_cap=90),
        use_denovo=False,
    )

    # Arm 4: JH v152d — JOHNNY'S FIXED 7-JUDGE 5-BB A100 DE NOVO + SMARTS BIOTRANSFORM COURT ON `v152b` BEDROCK!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v152d-v152b-denovo-smarts-ms0",
        title="CASMI26 v152d v152b DeNovo SMARTS ms0",
        tag_prefix="V152D",
        summary_md=(
            "> **Day-10 Final Arm #4 (`v152d` Johnny's FIXED 7-Judge 5-BB A100 *De Novo* + SMARTS Biotransform Court on `v152b`)**: "
            "Identical to `v152b` + FIXES both silent `v151e` bugs (`_V134_SITE_DIR` so `GL-v5 + ICE-v3` actually run on POS! + computes `dr_s36` "
            "from `_V132_DRFP_Z` so Johnny's Side-1 Embedding-Median `dr_vs_fw_k3` actually fires!) + integrates `CC0-1.0` 1-step NP metabolic "
            "SMARTS biotransforms (`±CH2, ±O, ±H2, ±Ac <= 4.5 ppm`) + `8-avg V12+RRKM` across `360` hardest dark-matter mols (R1-safe Tier-1 `@R2`, Tier-2 `@R4/R5`, Tier-3 tail)!"
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        meta_cfg=cfg_b,
        use_stage_d=False,
        use_denovo=True,
        denovo_kw=dict(allow_r1=False, max_mols_rerun=360, max_budget_s=2000.0),
    )

    # Arm 5: TJ v152e — FULL `#1` GOLD KITCHEN-SINK ROCKET (ALL 4 ORTHOGONAL GOLD LEVERS UNIFIED!)
    cfg_e = dict(cfg_b, enable_extreme_shield_unlock=True, ext_unlock_cap=15)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v152e-gold-kitchen-sink-ms0",
        title="CASMI26 v152e Gold KitchenSink ms0",
        tag_prefix="V152E",
        summary_md=(
            "> **Day-10 Final Arm #5 (`v152e` Full `#1` Gold Kitchen-Sink Rocket)**: Combines ALL 4 orthogonal Gold levers cleanly: "
            "(1) `v152b` Dual-Tier Unanimous POS + 8-Model Stepped-CE `V12+RRKM` NEG/blind + Unanimous Extreme `c0-no-e1/VT0` Stage-B Unlock (`cap=15`), "
            "(2) Full-Coverage Tiered `@R1/@R2/@R3` Stage-D Pure-Forward Outsider Rescue (`analog_cands` + `outsider_evidence` + `e1_cont` + `eng_lists`), "
            "(3) Fixed 7-Judge 5-BB A100 *De Novo* + `CC0-1.0` SMARTS Biotransform Court WITH Ultra-Strict Dark-Matter `@R1` Unlock (`allow_r1=True`, `lib_max<0.60`, 7/7 unanimous +0.15 raw)!"
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        meta_cfg=cfg_e,
        use_stage_d=True,
        stage_d_kw=dict(allow_r1_extreme=True, max_mols_rerun=380, max_rescues_cap=80),
        use_denovo=True,
        denovo_kw=dict(allow_r1=True, max_mols_rerun=300, max_budget_s=1750.0),
    )


if __name__ == "__main__":
    main()
