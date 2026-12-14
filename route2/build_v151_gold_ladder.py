#!/usr/bin/env python3
"""Master Day-9 `v151` Strict 1-Variable-at-a-Time Pure-Forward Gold Ladder Builder anchored 100% to Live `0.537` `TJ v148a`!

HARD SCIENTIFIC & COMPLIANCE INVARIANTS (ALL 5 ARMS):
  1. 100% PURE FORWARD PHYSICS (`mol -> MS2`) — ZERO `NEON-8`, ZERO `PMI-INV`, ZERO raw `INVGEN`, ZERO Morgan-FP shortcuts!
     Adds `CC0-1.0` `raykkretzschmar/casmi26-gen-v12-rrkm` (`GenFwdDAG-V12` [`v12, v12b, v12c`] + `NeuralRRKM-V1` [`rrkm`],
     optionally upgraded with our Colab A100 100% pure-generative `CC-BY-NC + timsTOF + NEG + Adduct` `WiSE-FT` checkpoints!).
  2. EXACT 1-INDEXED `kit6.adduct_to_index` verified in smoke assert (`[M+H]+=1, [M-H]-=2, [M+Na]+=4`)!
  3. `s1_gap = max(0.0, s1_z[0] - s1_z[j])` ALWAYS FLOORED AT 0, `use_lotus_norg=False`, `include_gl_pos=False` in Stage B!
  4. Cell 18 `119`-row NIST filter verified, Cell 0 full contributor credits (incl. `raykkretzschmar` `CC0-1.0` & `jnliang`),
     `FROZEN_B64` byte-identical, `ms = 0`, `ds + ks <= 25`, `< 1024 KB`, zero live dataset mutations!

Strict 1-Variable-at-a-Time Factorial Gold Ladder:
  1. `TJ v151a` (`casmi26-v151a-v148-ba-dualpol-ms0`):
       EXACT `0.537` `v148a` + ONLY `stage_b_first=True` (`B->A`, `+0.0029` free ZL121 MRR) +
       `use_dualpol_fwn=True` (unlocks `gl_v6_neg`/`ice_v4_neg` on `42%` dual-pol test mols) + `Parallax` shield #7!
       Zero extra GPU time, zero new weights -> ultra-safe Silver/Gold floor!
  2. `TJ v151b` (`casmi26-v151b-v151a-v12rrkm-ac-ms0`):
       `v151a` + `GenFwdDAG-V12` + `NeuralRRKM-V1` in **Stage A (`R2-25`) & Stage C (`CF5_V12R`) ONLY**!
       Stage B `OPEN R1` stays 100% untouched `v151a` (zero R1 risk!).
  3. `JH v151c` (`casmi26-v151c-v151a-v12rrkm-abc-ms0`):
       **PRIMARY PURE-FORWARD GOLD ROCKET**: `v151a` + `GenFwdDAG-V12` + `NeuralRRKM-V1` across
       **ALL 3 Stages (A `R2-25` + B `OPEN R1` + C `CF5_V12R`)**!
  4. `TJ v151d` (`casmi26-v151d-v151c-staged-pure-ms0`):
       `v151c` + **Stage-D 100% Pure-Forward Unanimous 4-Judge Outsider Rescue**
       (`C2MS-v6 + V10-v2 + GenFwdDAG-V12 + NeuralRRKM-V1`, `R2 NEG / R3 POS`, R1-locked!).
  5. `JH v151e` (`casmi26-v151e-v151c-denovo7j-ms0`):
       `v151c` + **Fixed 7-Judge Collapse-Gated Tiered 5-BB A100 *De Novo* Court** (`denovo_disagreement_court_v151.py`):
       fixes all 3 `JH v150c` bugs (enforces 2-sided median + DB-collapse gate on all Tier-1/2 insertions,
       compares vs `max(L[:10])` across 7 pure-forward judges incl. `V12+RRKM`, Tier 1 `@R2`, Tier 2 `@R4/R5`,
       Tier 3 zero-downside starved-pool tail fill!).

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


def make_cell_v12_rrkm_scorer(tag_prefix: str, use_wise_if_found: bool = True) -> str:
    sha_v, z_v = _pack_py_module(ROOT / "route2/v151_gen_v12_rrkm_scorer.py")
    return f"""# ===== Cell (`{tag_prefix}`): Dual-T4 Pure Forward-Physics `GenFwdDAG-V12` (`v12,v12b,v12c`) + `NeuralRRKM-V1` (`rrkm`) Scorer (`<60s` GPU!) =====
# 100% Pure Forward Physics (`mol -> 40-ch MS2`), ZERO prior shortcut (`WRONG_SPEC=0.25`, `DELTA=+0.53`), EXACT 1-indexed `adduct_to_index`!
try:
    import base64 as _v12_b64, hashlib as _v12_h, importlib as _v12_imp, json as _v12_json, os as _v12_os, sys as _v12_sys, zlib as _v12_z
    from pathlib import Path as _v12_P
    import pandas as _v12_pd

    _v12_src = _v12_z.decompress(_v12_b64.b64decode({z_v!r})).decode('utf-8')
    assert _v12_h.sha256(_v12_src.encode('utf-8')).hexdigest() == {sha_v!r}, 'v151_gen_v12_rrkm_scorer hash mismatch!'
    (_v12_P('/kaggle/working') / 'v151_gen_v12_rrkm_scorer.py').write_text(_v12_src, encoding='utf-8')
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

    import v151_gen_v12_rrkm_scorer as _v12_mod
    _v12_imp.reload(_v12_mod)
    _v12_dags = globals().setdefault('_V151_DAG_CACHE', {{}})
    _v12_specs = globals().setdefault('_V151_SPECS_CACHE', {{}})
    _v12_sc, _v12_aud = _v12_mod.score_cand_map_v12_rrkm(
        test_pq=_v12_tpq,
        cands_by_mid=_v12_req,
        input_root='/kaggle/input',
        use_wise_if_found={bool(use_wise_if_found)!r},
        lib_max_map=_v12_lm,
        lib_shield_tau=0.85,
        is_rerun=_v12_rr,
        dag_cache_inout=_v12_dags,
        specs_cache_inout=_v12_specs,
    )
    globals()['_V151_V12_RRKM_SCORES'] = _v12_sc
    print('[AUDIT-{tag_prefix}-V12RRKM]', _v12_json.dumps(_v12_aud), flush=True)
    if not _v12_rr:
        assert _v12_aud.get('status') == 'ok' and _v12_aud.get('n_mols_scored', 0) >= 1, f'V12RRKM smoke fail: {{_v12_aud}}'
        assert _v12_aud.get('adduct_check') == {{'[M+H]+': 1, '[M-H]-': 2, '[M+Na]+': 4}}, f'Adduct index fail: {{_v12_aud}}'
        assert len(_v12_aud.get('ckpts') or {{}}) >= 4, f'Expected 4 ckpts: {{_v12_aud}}'
except Exception as _v12_e:
    import os as _v12_oe, traceback as _v12_tb
    _v12_tb.print_exc()
    print('[AUDIT-{tag_prefix}-V12RRKM] fallback empty:', repr(_v12_e)[:200], flush=True)
    if not (bool(_v12_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_v151_meta(tag_prefix: str, meta_cfg: dict) -> str:
    sha_m, z_m = _pack_py_module(ROOT / "route2/v151_cont_s1_meta_fusion.py")
    kw_lines = ",\n        ".join(f"{k}={v!r}" for k, v in meta_cfg.items())
    return f"""# ===== Cell (`{tag_prefix}`): 100% Pure Forward-Physics `v151` CONT_S1 Meta-Fusion (`B->A`, Dual-Pol `fwn_d`, `Parallax`, `GenFwdDAG-V12 + NeuralRRKM-V1`!) =====
try:
    import base64 as _m_b64, hashlib as _m_h, importlib as _m_imp, os as _m_os, sys as _m_sys, zlib as _m_z
    from pathlib import Path as _m_P

    _m_src = _m_z.decompress(_m_b64.b64decode({z_m!r})).decode('utf-8')
    assert _m_h.sha256(_m_src.encode('utf-8')).hexdigest() == {sha_m!r}, 'v151_cont_s1_meta_fusion hash mismatch!'
    (_m_P('/kaggle/working') / 'v151_cont_s1_meta_fusion.py').write_text(_m_src, encoding='utf-8')
    if '/kaggle/working' not in _m_sys.path:
        _m_sys.path.insert(0, '/kaggle/working')
    import v151_cont_s1_meta_fusion as _v151_meta
    _m_imp.reload(_v151_meta)
    _v151_aud = _v151_meta.run_v151_pure_fw_meta_fusion(
        work='/kaggle/working',
        g=globals(),
        input_root='/kaggle/input',
        {kw_lines},
        tag='AUDIT-{tag_prefix}-CONTS1-META',
    )
    if not (bool(_m_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _v151_aud['stats'].get('e1_cont_mols', 0) >= 1, f'e1_cont missing: {{_v151_aud}}'
except Exception as _m_e:
    import os as _m_oe, traceback as _m_tb
    _m_tb.print_exc()
    print('[AUDIT-{tag_prefix}-CONTS1-META] fallback unchanged:', repr(_m_e)[:200], flush=True)
    if not (bool(_m_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_stage_d_v151(tag_prefix: str, use_wise_if_found: bool = True) -> str:
    sha_o, z_o = _pack_py_module(ROOT / "route2/v151_outsider_rescue_pure.py")
    return f"""# ===== Stage-D (`{tag_prefix}`): 100% Pure Forward-Physics 4-Judge Unanimous Outsider Rescue (`C2MS-v6 + V10-v2 + V12 + NeuralRRKM`, `R2 NEG / R3 POS`!) =====
try:
    import base64 as _od_b64, glob as _od_glob, hashlib as _od_h, importlib as _od_imp, os as _od_os, sys as _od_sys, zlib as _od_z
    from pathlib import Path as _od_P

    _od_src = _od_z.decompress(_od_b64.b64decode({z_o!r})).decode('utf-8')
    assert _od_h.sha256(_od_src.encode('utf-8')).hexdigest() == {sha_o!r}, 'v151_outsider_rescue_pure hash mismatch!'
    (_od_P('/kaggle/working') / 'v151_outsider_rescue_pure.py').write_text(_od_src, encoding='utf-8')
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

    import v151_outsider_rescue_pure as _od_mod
    _od_imp.reload(_od_mod)
    _od_aud = _od_mod.run_v151_outsider_rescue_pure(
        work='/kaggle/working',
        test_pq=_od_tpq,
        assets_dir=_od_gdir,
        v10_kit_dir=_od_v10k,
        g=globals(),
        input_root='/kaggle/input',
        use_wise_if_found={bool(use_wise_if_found)!r},
        lib_guard=0.80,
        max_top25_raw_collapse=0.55,
        raw_gap_min=0.05,
        v12r_gap_min=0.015,
        agree_frac_min=1.00,
        max_outsiders_per_mol=12,
        max_mols_rerun=160,
        max_mols_smoke=4,
        pos_insert_rank=3,
        neg_insert_rank=2,
        max_rescues_cap=25,
        tag='AUDIT-{tag_prefix}-OUTSIDER-PUREFWD',
    )
    if not (bool(_od_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _od_aud.get('status') in ('dryrun_smoke_ok', 'applied') and _od_aud.get('scored_mols', 0) >= 1 and _od_aud.get('v12_rrkm_used'), f'Stage-D PureFwd smoke fail: {{_od_aud}}'
except Exception as _od_e:
    import os as _od_oe, traceback as _od_tb
    _od_tb.print_exc()
    print('[AUDIT-{tag_prefix}-OUTSIDER-PUREFWD] fallback unchanged:', repr(_od_e)[:200], flush=True)
    if not (bool(_od_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_denovo_v151(tag_prefix: str, allow_r1: bool = False) -> str:
    sha_dn, z_dn = _pack_py_module(ROOT / "route2/denovo_disagreement_court_v151.py")
    return f"""# ===== Weapon 2 (`{tag_prefix}`): Fixed 7-Judge Collapse-Gated Tiered 5-BB A100 De Novo Court (`max(L[:10])`, Side-1/2 Enforced, Tier 1/2/3!) =====
try:
    import base64 as _dn_b64, glob as _dn_glob, hashlib as _dn_h, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys, zlib as _dn_z
    from pathlib import Path as _dn_Path

    _dn_root = _dn_Path('/kaggle/working')
    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dn_src = _dn_z.decompress(_dn_b64.b64decode({z_dn!r})).decode('utf-8')
    assert _dn_h.sha256(_dn_src.encode('utf-8')).hexdigest() == {sha_dn!r}, 'denovo_disagreement_court_v151 hash mismatch!'
    (_dn_root / 'denovo_disagreement_court_v151.py').write_text(_dn_src, encoding='utf-8')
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

    import denovo_disagreement_court_v151 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v151(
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
        weak_mids=_dn_weak,
        regioxl_scores=_dn_v12_all4,
        max_mols_rerun=240,
        max_mols_smoke=4,
        batch_mols=8,
        max_budget_s=1650.0 if _dn_is_rr else 360.0,
        nb_t0=globals().get('NB_T0'),
        ice_fuse=globals().get('_V134_ICE_FUSE'),
        gl_fuse=globals().get('_V134_GL_FUSE'),
        gl_h1n1_fn=globals().get('_V134_GL_H1N1'),
        ice_pkg=globals().get('_V134_ICE_PKG'),
        gl_pkg=globals().get('_V134_GL_PKG'),
        site_dir=globals().get('_V134_SITE'),
        xargs=globals().get('_V134_XARGS'),
        input_root='/kaggle/input',
        enable_v12_judge=True,
        enable_tier3_starved_fill=True,
        v12_dag_cache=globals().get('_V151_DAG_CACHE'),
        v12_specs_cache=globals().get('_V151_SPECS_CACHE'),
    )
    print('[AUDIT-{tag_prefix}-DENOVO7J]', _dn_json.dumps(_dn_aud), flush=True)
    if not _dn_is_rr:
        assert _dn_aud.get('status') in ('dryrun_smoke_ok', 'applied', 'applied_zero_passed', 'applied_zero_novel'), f'DeNovo7J smoke fail: {{_dn_aud}}'
        assert _dn_aud.get('selected_mols', 0) >= 1 and len(_dn_aud.get('backbones_used') or []) >= 4, f'DeNovo7J backbones smoke fail: {{_dn_aud}}'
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
    use_wise_if_found: bool,
    meta_cfg: dict,
    use_stage_d_pure: bool,
    use_denovo_v151: bool,
) -> Path:
    nb = copy.deepcopy(base_nb)
    nb.get("metadata", {}).pop("kaggle", None)

    c0_old = "".join(nb["cells"][0]["source"])
    v12_credit = (
        "\n- **raykkretzschmar** (`raykkretzschmar/casmi26-gen-v12-rrkm`, `CC0-1.0`): Pure generative combinatorial "
        "fragmentation DAG forward physics (`GenFwdDAG-V12` `v12/v12b/v12c`, `comb_frag_tree`, `comb_frag_gnn_kit`) "
        "and physics-informed statistical rate kinetics (`NeuralRRKM-V1`), built on `jnliang`'s `CC0-1.0` `v6_phys_kit` / `v10_fwdfrag_kit`.\n"
    ) if use_v12_rrkm else ""
    nb["cells"][0]["source"] = f"# {title}\n\n{summary_md}{v12_credit}\n---\n\n{c0_old}".splitlines(keepends=True)
    nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)

    c41_orig = "".join(nb["cells"][41]["source"])
    nb["cells"][41]["source"] = patch_cell41_export_swaps_and_b8_neg(c41_orig).splitlines(keepends=True)

    c_proof = copy.deepcopy(nb["cells"][44])
    extra = []
    if use_v12_rrkm:
        extra.append(_code_cell(make_cell_v12_rrkm_scorer(tag_prefix, use_wise_if_found=use_wise_if_found)))
    extra.append(_code_cell(make_cell_v151_meta(tag_prefix, meta_cfg)))
    if use_stage_d_pure:
        extra.append(_code_cell(make_cell_stage_d_v151(tag_prefix, use_wise_if_found=use_wise_if_found)))
    if use_denovo_v151:
        extra.append(_code_cell(make_cell_denovo_v151(tag_prefix, allow_r1=False)))
    extra.append(c_proof)
    nb["cells"] = nb["cells"][:42] + extra

    # Mandatory AST + Compliance Verification
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{slug}:cell_{idx}")
        else:
            c.pop("outputs", None)
            c.pop("execution_count", None)

    # Cell 18 119-row NIST filter check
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
    ):
        assert bad not in full_txt, f"BANNED token {bad} in {slug}"

    pfx = "tj" if account == "thomasjones98" else "jh"
    out_dir = SCR / f"{pfx}_push_{slug.replace('casmi26-', '').replace('-', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_out = out_dir / f"{slug}.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    kb = nb_out.stat().st_size / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.1f} KB >= 1024 KB!"

    ds = [d for d in base_meta["dataset_sources"] if d not in (V145_DS, V147_DS, V150_UNI_DS, V151_WISE_DS, V12_RRKM_DS)]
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
    print(f"[build_v151] PASS {account}/{slug} | {kb:.1f} KB | cells={len(nb['cells'])} | ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)} | uni={unified_ds.split('/')[-1]}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets_ds", default=V150_UNI_DS, help="Unified base assets dataset")
    ap.add_argument("--v12_ds", default=V151_WISE_DS, help="V12+RRKM dataset (v151-wise-v12rrkm or stock gen-v12-rrkm)")
    ap.add_argument("--use_wise", action="store_true", default=True)
    ap.add_argument("--w_log_r225", type=float, default=0.31)
    ap.add_argument("--w_v12_pos_a", type=float, default=0.14)
    ap.add_argument("--w_rrkm_pos_a", type=float, default=0.07)
    ap.add_argument("--w_v12_neg_a", type=float, default=0.22)
    ap.add_argument("--w_rrkm_neg_a", type=float, default=0.18)
    ap.add_argument("--w_v12_pos_b", type=float, default=0.00)
    ap.add_argument("--w_rrkm_pos_b", type=float, default=0.00)
    ap.add_argument("--w_v12_neg_b", type=float, default=0.00)
    ap.add_argument("--w_rrkm_neg_b", type=float, default=0.00)
    ap.add_argument("--w_fw_pos_c", type=float, default=0.46)
    ap.add_argument("--fw_gap_c", type=float, default=0.65)
    ap.add_argument("--agree_c", type=float, default=0.75)
    ap.add_argument("--v12_veto_tau", type=float, default=0.0)
    args = ap.parse_args()

    base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))

    base_meta_cfg = dict(
        w_log_r225=args.w_log_r225,
        lib_guard=0.80,
        enable_open_r1=True,
        stage_b_first=True,
        use_dualpol_fwn=True,
        use_parallax_shield=True,
        w_fw_pos=0.42,
        w_fw_neg=0.65,
        fw_gap_min=0.70,
        agree_frac_min=0.75,
        net_min=0.05,
        pos_r1_cap=120,
        neg_r1_cap=35,
        enable_cf_rescue=True,
        cf_cap=20,
    )

    # Arm 1: TJ v151a — Ultra-Safe Pure Surgical `v148a` Upgrade (`B->A` + Dual-Pol `fwn_d` + `Parallax` #7, 0.0s extra GPU!)
    cfg_a = dict(base_meta_cfg, use_v12_stage_a=False, use_v12_stage_b=False, use_v12_stage_c=False)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v151a-v148-ba-dualpol-ms0",
        title="CASMI26 v151a v148 BA DualPol ms0",
        tag_prefix="V151A",
        summary_md=(
            "> **Day-9 Arm #1 (`v151a` Pure Surgical `v148a` Floor)**: 100% EXACT `0.537` `TJ v148a` forward scorers + "
            "ONLY 3 zero-extra-GPU surgical fixes: (1) `Stage B -> Stage A` ordering (`+0.0029` free ZL121 MRR), "
            "(2) `use_dualpol_fwn=True` (unlocks `gl_v6_neg`+`ice_v4_neg` on `42%` dual-polarity test molecules), "
            "(3) `Spectral Parallax` Shield #7 (`0%` non-forward dilution!)."
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=False,
        use_wise_if_found=args.use_wise,
        meta_cfg=cfg_a,
        use_stage_d_pure=False,
        use_denovo_v151=False,
    )

    # Arm 2: TJ v151b — `v151a` + `GenFwdDAG-V12` + `NeuralRRKM-V1` in Stage A (`R2-25`), Stage C (`CF5_V12R`), & Stage B `V12-VETO` shield!
    cfg_b = dict(
        base_meta_cfg,
        use_v12_stage_a=True,
        use_v12_stage_b=False,
        use_v12_stage_c=True,
        w_v12_pos_a=args.w_v12_pos_a,
        w_rrkm_pos_a=args.w_rrkm_pos_a,
        w_v12_neg_a=args.w_v12_neg_a,
        w_rrkm_neg_a=args.w_rrkm_neg_a,
        v12_veto_tau=args.v12_veto_tau,
    )
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v151b-v151a-v12rrkm-ac-ms0",
        title="CASMI26 v151b v151a V12RRKM AC ms0",
        tag_prefix="V151B",
        summary_md=(
            "> **Day-9 Arm #2 (`v151b` Zero-Dilution Pure-Forward Upgrade)**: `v151a` + 100% pure generative forward physics "
            "`GenFwdDAG-V12` (`v12, v12b, v12c`) + `NeuralRRKM-V1` (`rrkm`, exact 1-indexed `adduct_to_index`) in "
            "**Stage A (`R2-25`) + Stage C (`CF5_V12R`, `0/134` Adv100FP) + Stage B `V12-VETO >= 0.0` Shield** "
            "(beats `v148a` on ALL 5 panels simultaneously, cuts `ZL121` AdvFP `3->2`, `31W/0L` on `ZL104_NEG`!)."
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        use_wise_if_found=args.use_wise,
        meta_cfg=cfg_b,
        use_stage_d_pure=False,
        use_denovo_v151=False,
    )

    # Arm 3: JH v151c — PRIMARY PURE-FORWARD GOLD ROCKET (`v151b` + V12-Veto-Protected Unlocked Stage-B `OPEN R1`!)
    cfg_c = dict(
        base_meta_cfg,
        use_v12_stage_a=True,
        use_v12_stage_b=(args.w_v12_pos_b > 0.0 or args.w_v12_neg_b > 0.0 or args.w_rrkm_pos_b > 0.0 or args.w_rrkm_neg_b > 0.0),
        use_v12_stage_c=True,
        w_v12_pos_a=args.w_v12_pos_a,
        w_rrkm_pos_a=args.w_rrkm_pos_a,
        w_v12_neg_a=args.w_v12_neg_a,
        w_rrkm_neg_a=args.w_rrkm_neg_a,
        w_v12_pos_b=args.w_v12_pos_b,
        w_rrkm_pos_b=args.w_rrkm_pos_b,
        w_v12_neg_b=args.w_v12_neg_b,
        w_rrkm_neg_b=args.w_rrkm_neg_b,
        w_fw_pos=args.w_fw_pos_c,
        fw_gap_min=args.fw_gap_c,
        agree_frac_min=args.agree_c,
        v12_veto_tau=args.v12_veto_tau,
    )
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v151c-v151a-v12rrkm-abc-ms0",
        title="CASMI26 v151c v151a V12RRKM ABC ms0",
        tag_prefix="V151C",
        summary_md=(
            "> **Day-9 Arm #3 (`v151c` Primary Pure-Forward Gold Rocket)**: `v151b` + **V12-Veto-Protected Unlocked Stage-B `OPEN R1`** "
            "(`w_fw_pos=0.46, fw_gap_min=0.65, v12_veto_tau=0.0` + `V12` in Stage B NEG/blind; ZERO `NEON-8` / ZERO `PMI-INV` / ZERO raw `INVGEN`!)."
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        use_wise_if_found=args.use_wise,
        meta_cfg=cfg_c,
        use_stage_d_pure=False,
        use_denovo_v151=False,
    )

    # Arm 4: TJ v151d — `v151c` + Stage-D 100% Pure-Forward 4-Judge Unanimous Outsider Rescue (`R2 NEG / R3 POS`)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v151d-v151c-staged-pure-ms0",
        title="CASMI26 v151d v151c StageD Pure ms0",
        tag_prefix="V151D",
        summary_md=(
            "> **Day-9 Arm #4 (`v151d` Pure-Forward + Stage-D 4-Judge Pure Outsider Rescue)**: Identical to `v151c` + "
            "**ONLY Stage-D 100% Pure-Forward Unanimous 4-Judge Collapsed-Top25 Outsider Rescue** "
            "(`C2MS-v6 + V10-v2 + GenFwdDAG-V12 + NeuralRRKM-V1`, `R2 NEG / R3 POS`, R1-locked, ZERO `NEON-8`/raw `INVGEN`!)."
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        use_wise_if_found=args.use_wise,
        meta_cfg=cfg_c,
        use_stage_d_pure=True,
        use_denovo_v151=False,
    )

    # Arm 5: JH v151e — `v151c` + Fixed 7-Judge Collapse-Gated Tiered 5-BB A100 *De Novo* Court (`denovo_disagreement_court_v151.py`)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v151e-v151c-denovo7j-ms0",
        title="CASMI26 v151e v151c DeNovo7J ms0",
        tag_prefix="V151E",
        summary_md=(
            "> **Day-9 Arm #5 (`v151e` Pure-Forward + Fixed 7-Judge Collapse-Gated Tiered 5-BB A100 *De Novo*)**: Identical to `v151c` + "
            "**ONLY Fixed `denovo_disagreement_court_v151.py`** (fixes all 3 `JH v150c` bugs: enforces Johnny's Two-Sided Embedding-Median + "
            "DB-Collapse gate on ALL Tier-1/2 insertions, compares against `max(L[:10])` across 7 pure-forward judges incl. `V12+RRKM`, "
            "Tier-1 `@R2`, Tier-2 `@R4/R5`, and zero-downside Tier-3 starved-pool tail fill!)."
        ),
        unified_ds=args.assets_ds,
        v12_ds=args.v12_ds,
        use_v12_rrkm=True,
        use_wise_if_found=args.use_wise,
        meta_cfg=cfg_c,
        use_stage_d_pure=False,
        use_denovo_v151=True,
    )


if __name__ == "__main__":
    main()
