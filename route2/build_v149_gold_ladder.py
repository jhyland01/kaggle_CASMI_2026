#!/usr/bin/env python3
"""Master Day-7 `v149` 3-Paradigm Bayesian Gold -> `#1` Ladder Builder (`ms=0`, `tot=25 <= 25`, ZERO new datasets!).

Built strictly on `#1` hidden-decimal `v146d` bedrock (Cell 18 119-row NIST filter + Cell 0 full
contributor attributions + Cell 7 4-line read-only `v148_e1_cont_scores.json` export [`FROZEN_B64`
100% byte-identical!]) reusing ALREADY-MOUNTED `casmi26-v145-all-assets` + `casmi26-v147-a100-assets`
(`ds=24, ks=1, ms=0, tot=25 <= 25`, ZERO dataset uploads, ZERO live dataset mutations!).

Core Breakthrough (`368` Strictly Zero-Leakage Molecules, `0%` Train Overlap):
  - **3-Model Inverse Generative `p(SMILES | spectrum)` Court (`INV_PRO`, `~2.5 min` T4)**:
      1. `Backbone-10 MultiSpec SWA` (`encode_multispec_bag`: joint multi-CE + dual-polarity 12L DCA)
      2. `Arm2_B8v4_Latent_T6` (`T=6` recurrent latent reasoning — `#1` single B8: `0.7294` EXPA, `0.6318` ZL117!)
      3. `Arm4_B8v4_GARL` (`0.7171` EXPA, `0.6241` ZL117)
      * Cures the `-4.5` nat stereo SMILES bug (`Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)`)
        + safe token truncation + exact FP32 Fourier physics (`62831.8594`)!
  - **3-Paradigm Continuous Bayesian Fusion** `(1-a-b)*z(s1_obs [w/ fixed LOTUS 151,885!]) + a*hyb(FW_orth) + b*hyb(INV_PRO)`:
      * `ZL117_POS` (`timsTOF` POS, 0% overlap): `+0.0220` to `+0.0265` MRR (`4-6 TP / 1-2 FP`)!
      * `EXPA_GNPS150` (GNPS POS, 0% overlap):   `+0.0363` to `+0.0397` MRR (`12-13 TP / 3 FP = 80-81%`)!
      * `ZL101_NEG` (`timsTOF` NEG, 0% overlap): **`+0.0933` to `+0.1225` MRR (`12-19 TP / 3-5 FP = 79-80%`)!!**
  - **Stage-D Collapsed-Top25 Unanimous 3-Paradigm Outsider Rescue** (`+0.0103` `ZL104_NEG` `100%` prec, `R2 NEG / R3 POS`).
  - **Weapon 2 Batched (`B=8`) 5-Backbone A100 De Novo + Johnny's Two-Sided Embedding-Median Court**.

Four Orthogonal Day-7 Ladder Arms (tunable via CLI flags right after `TJ v148a` live LB lands!):
  1. `TJ v149a` (`3P Balanced Gold`): `3P_Balanced` POS (`a=.35,b=.15,m=.20,ag=.65`) + `3P_NEG_Bal` NEG (`a=.40,b=.35,m=.10,ag=.60`) + `LOTUS 151,885` + `CF3/CF5`!
  2. `JH v149b` (`3P FullBay + Batched 5-BB De Novo R2/R3`): `3P_FullBay` POS (`a=.35,b=.15,m=.05,ag=0`) + `3P_NEG_Full` NEG (`a=.40,b=.40,m=.05,ag=0`) + Batched `B=8` 5-BB De Novo (`R2 weak / R3 nonweak`)!
  3. `TJ v149c` (`3P Full Gold Rocket + Stage-D + De Novo @R1`): `3P_FullBay` POS + `3P_NEG_Bold` NEG (`a=.45,b=.40,m=.00` -> `+0.1225` ZL101_NEG!) + Stage-D Outsider Rescue + Batched 5-BB De Novo `@R1`!
  4. `JH v149d` (`Adaptive Safety Shield / Bold Arm`): `--v149d_mode safe_pos_lock` (POS R1-locked + `3P_NEG_Full` `+0.1050` + 3P `R2-25` + Stage-D + De Novo `R2/R3`) OR `--v149d_mode bold_pos_neg`!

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
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146D_DIR = SCR / "jh_push_v146d_san531_cf3arch_ms0"
V146D_NB = V146D_DIR / "casmi26-v146d-san531-cf3arch-ms0.ipynb"
V146D_META = V146D_DIR / "kernel-metadata.json"
A100_DS = "thomasjones98/casmi26-v147-a100-assets"


def _pack_py_module(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    zb64 = base64.b64encode(zlib.compress(raw.encode("utf-8"), level=9)).decode("ascii")
    return sha, zb64


def patch_cell7_runner_readonly_export(cell7_src: str) -> str:
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from route2.build_v148a_conts1_gold import patch_cell7_runner_readonly_export as _p7
    return _p7(cell7_src)


def patch_cell41_with_invgen_3p(cell41_src: str, tag_prefix: str) -> str:
    """Keep `#1` hidden-decimal `v146d` Cell 41 100% intact + export `_V147_C41_SWAPPED_MIDS` +
    embed & run `v149_invgen_3p_scorer.py` (`Backbone-10 MultiSpec SWA` + `Arm2_Latent_T6` +
    `Arm4_B8v4_GARL` across ALL 400 mols POS+NEG, stereo-stripped, FP32 Fourier `62831.8594`, `~2.5m` T4)!"""
    target = "    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))"
    assert target in cell41_src, "Could not locate audit['changed'] in Cell 41"
    patched = cell41_src.replace(
        target,
        "    g['_V147_C41_SWAPPED_MIDS'] = set(picks.keys())\n" + target,
        1,
    )
    sha_inv, z_inv = _pack_py_module(ROOT / "route2/v149_invgen_3p_scorer.py")
    tail = f"""

# ===== v149 3-Model Inverse Generative `p(SMILES|spec)` Court (`B10_MultiSpec + Arm2_Latent_T6 + Arm4_GARL`, stereo-stripped, FP32 Fourier!) =====
try:
    import base64 as _ig_b64, glob as _ig_glob, hashlib as _ig_h, importlib as _ig_imp, json as _ig_json, os as _ig_os, sys as _ig_sys, zlib as _ig_z
    from pathlib import Path as _ig_P
    import pandas as _ig_pd

    _ig_src = _ig_z.decompress(_ig_b64.b64decode({z_inv!r})).decode('utf-8')
    assert _ig_h.sha256(_ig_src.encode('utf-8')).hexdigest() == {sha_inv!r}, 'v149_invgen_3p_scorer hash mismatch!'
    (_ig_P('/kaggle/working') / 'v149_invgen_3p_scorer.py').write_text(_ig_src, encoding='utf-8')
    if '/kaggle/working' not in _ig_sys.path:
        _ig_sys.path.insert(0, '/kaggle/working')

    _ig_h1 = sorted(_ig_glob.glob('/kaggle/input/**/arm4_b8_garl_best_fp16.pt', recursive=True))
    assert _ig_h1, 'Missing casmi26-v147-a100-assets!'
    _ig_a100 = str(_ig_P(_ig_h1[0]).parent)
    globals()['_V147_A100_DIR'] = _ig_a100

    _ig_gdir = str(globals().get('_V145_GOLD_DIR') or '')
    if not _ig_os.path.isdir(_ig_gdir):
        _gh = sorted(_ig_glob.glob('/kaggle/input/**/backbone10_multispec_swa_fp16.pt', recursive=True))
        assert _gh, 'Missing casmi26-v145-all-assets!'
        _ig_gdir = str(_ig_P(_gh[0]).parent)
        globals()['_V145_GOLD_DIR'] = _ig_gdir

    _ig_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _ig_os.path.isfile(_ig_tpq):
        _ig_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    _ig_rr = bool(_ig_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _ig_sub = _ig_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _ig_req = {{}}
    for _m, _s in zip(_ig_sub['molecule_id'].astype(str), _ig_sub['smiles']):
        _L = [t.strip() for t in str(_s).split(';') if t.strip()][:25]
        if len(_L) >= 2 and _L[0] not in ('', 'C', 'CC', 'CCC'):
            _ig_req[_m] = _L

    import v149_invgen_3p_scorer as _ig_mod
    _ig_imp.reload(_ig_mod)
    _ig_pro, _ig_per, _ig_aud = _ig_mod.score_test_invgen_3p_v149(
        test_pq=_ig_tpq,
        cands_by_mid=_ig_req,
        assets_dir=_ig_gdir,
        a100_assets_dir=_ig_a100,
        batch_size=32,
        budget_s=420.0 if _ig_rr else 180.0,
    )
    globals()['_V149_INVGEN_SCORES'] = _ig_pro
    globals()['_V149_INVGEN_PER_MODEL'] = _ig_per
    globals()['_V147_B8_GARL_SCORES'] = _ig_per.get('arm4') or {{}}
    print('[AUDIT-{tag_prefix}-INVGEN-3P]', _ig_json.dumps(_ig_aud), flush=True)
    if not _ig_rr:
        assert _ig_aud.get('status') == 'ok' and _ig_aud.get('scored_mols', 0) >= 1, f'INVGEN smoke fail: {{_ig_aud}}'
        for _mk in ('b10', 'arm2', 'arm4'):
            assert abs(float((_ig_aud.get('fourier_max') or {{}}).get(_mk, 0.0)) - 62831.8594) < 0.1, f'Fourier drift {{_mk}}: {{_ig_aud}}'
except Exception as _ig_e:
    import os as _ig_oe, traceback as _ig_tb
    _ig_tb.print_exc()
    print('[AUDIT-{tag_prefix}-INVGEN-3P] fallback empty:', repr(_ig_e)[:200], flush=True)
    if not (bool(_ig_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""
    return patched + tail


def make_cell42_bayesian_meta(tag_prefix: str, meta_cfg: dict) -> str:
    sha_m, z_m = _pack_py_module(ROOT / "route2/v149_cont_s1_meta_fusion.py")
    kw_lines = ",\n        ".join(f"{k}={v!r}" for k, v in meta_cfg.items())
    return f"""# ===== Cell 42 (`{tag_prefix}`): 3-Paradigm Continuous Bayesian Meta-Fusion (`Stage-1 + Forward + InverseGen INV_PRO` + `LOTUS 151,885` + `CF3/CF5`) =====
try:
    import base64 as _m_b64, hashlib as _m_h, importlib as _m_imp, os as _m_os, sys as _m_sys, zlib as _m_z
    from pathlib import Path as _m_P

    _m_src = _m_z.decompress(_m_b64.b64decode({z_m!r})).decode('utf-8')
    assert _m_h.sha256(_m_src.encode('utf-8')).hexdigest() == {sha_m!r}, 'v149_cont_s1_meta_fusion hash mismatch!'
    (_m_P('/kaggle/working') / 'v149_cont_s1_meta_fusion.py').write_text(_m_src, encoding='utf-8')
    if '/kaggle/working' not in _m_sys.path:
        _m_sys.path.insert(0, '/kaggle/working')
    import v149_cont_s1_meta_fusion as _v149_meta
    _m_imp.reload(_v149_meta)
    _v149_meta_aud = _v149_meta.run_v149_cont_s1_meta_fusion(
        work='/kaggle/working',
        g=globals(),
        input_root='/kaggle/input',
        {kw_lines},
        tag='AUDIT-{tag_prefix}-3P-BAYESIAN',
    )
    if not (bool(_m_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _v149_meta_aud['stats'].get('lotus_keys', 0) >= 100000, f'LOTUS fix check failed: {{_v149_meta_aud}}'
        assert _v149_meta_aud['stats'].get('invgen_mols', 0) >= 1, f'INVGEN scores missing: {{_v149_meta_aud}}'
        assert _v149_meta_aud['stats'].get('e1_cont_mols', 0) >= 1, f'e1_cont missing: {{_v149_meta_aud}}'
except Exception as _m_e:
    import os as _m_oe, traceback as _m_tb
    _m_tb.print_exc()
    print('[AUDIT-{tag_prefix}-3P-BAYESIAN] fallback unchanged:', repr(_m_e)[:200], flush=True)
    if not (bool(_m_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_stage_d(tag_prefix: str) -> str:
    sha_o, z_o = _pack_py_module(ROOT / "route2/v149_outsider_rescue.py")
    return f"""# ===== Stage-D (`{tag_prefix}`): Collapsed-Top25 Unanimous 3-Paradigm Outsider Rescue (`R2 NEG / R3 POS`, `<45s` GPU) =====
try:
    import base64 as _od_b64, glob as _od_glob, hashlib as _od_h, importlib as _od_imp, os as _od_os, sys as _od_sys, zlib as _od_z
    from pathlib import Path as _od_P

    _od_src = _od_z.decompress(_od_b64.b64decode({z_o!r})).decode('utf-8')
    assert _od_h.sha256(_od_src.encode('utf-8')).hexdigest() == {sha_o!r}, 'v149_outsider_rescue hash mismatch!'
    (_od_P('/kaggle/working') / 'v149_outsider_rescue.py').write_text(_od_src, encoding='utf-8')
    if '/kaggle/working' not in _od_sys.path:
        _od_sys.path.insert(0, '/kaggle/working')

    _od_a100 = str(globals().get('_V147_A100_DIR') or '')
    _od_gdir = str(globals().get('_V145_GOLD_DIR') or '')
    _od_v10k = str(globals().get('_V145_V10_KIT_DIR') or '')
    if not _od_os.path.isfile(_od_os.path.join(_od_v10k, 'v10_fwdfrag_kit.py')):
        _h10 = sorted(_od_glob.glob('/kaggle/input/**/v10_fwdfrag_kit.py', recursive=True))
        assert _h10, 'Missing v10_fwdfrag_kit.py!'
        _od_v10k = str(_od_P(_h10[0]).parent)
    _od_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _od_os.path.isfile(_od_tpq):
        _od_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    import v149_outsider_rescue as _od_mod
    _od_imp.reload(_od_mod)
    _od_aud = _od_mod.run_v149_outsider_rescue(
        work='/kaggle/working',
        test_pq=_od_tpq,
        assets_dir=_od_gdir,
        v149_assets_dir=_od_a100,
        v10_kit_dir=_od_v10k,
        g=globals(),
        input_root='/kaggle/input',
        lib_guard=0.80,
        max_top25_raw_collapse=0.55,
        raw_gap_min=0.05,
        agree_frac_min=1.00,
        max_outsiders_per_mol=12,
        max_mols_rerun=160,
        max_mols_smoke=4,
        pos_insert_rank=3,
        neg_insert_rank=2,
        max_rescues_cap=25,
        tag='AUDIT-{tag_prefix}-OUTSIDER-RESCUE',
    )
    if not (bool(_od_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _od_aud.get('status') in ('dryrun_smoke_ok', 'applied') and _od_aud.get('scored_mols', 0) >= 1 and _od_aud.get('invgen_used'), f'Stage-D smoke fail: {{_od_aud}}'
except Exception as _od_e:
    import os as _od_oe, traceback as _od_tb
    _od_tb.print_exc()
    print('[AUDIT-{tag_prefix}-OUTSIDER-RESCUE] fallback unchanged:', repr(_od_e)[:200], flush=True)
    if not (bool(_od_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_denovo_v149(tag_prefix: str, allow_r1: bool) -> str:
    sha_dn, z_dn = _pack_py_module(ROOT / "route2/denovo_disagreement_court_v149.py")
    return f"""# ===== Weapon 2 (`{tag_prefix}`): Batched (`B=8`, ~4x Faster!) 5-BB A100 De Novo + Johnny's Two-Sided Embedding-Median Court (`allow_r1={allow_r1}`) =====
try:
    import base64 as _dn_b64, glob as _dn_glob, hashlib as _dn_h, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys, zlib as _dn_z
    from pathlib import Path as _dn_Path

    _dn_root = _dn_Path('/kaggle/working')
    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dn_src = _dn_z.decompress(_dn_b64.b64decode({z_dn!r})).decode('utf-8')
    assert _dn_h.sha256(_dn_src.encode('utf-8')).hexdigest() == {sha_dn!r}, 'denovo_disagreement_court_v149 hash mismatch!'
    (_dn_root / 'denovo_disagreement_court_v149.py').write_text(_dn_src, encoding='utf-8')
    if '/kaggle/working' not in _dn_sys.path:
        _dn_sys.path.insert(0, '/kaggle/working')

    _dn_a100 = _dn_Path(str(globals().get('_V147_A100_DIR') or ''))
    if not (_dn_a100 / 'arm4_b8_garl_best_fp16.pt').is_file():
        _ha = sorted(_dn_glob.glob('/kaggle/input/**/arm4_b8_garl_best_fp16.pt', recursive=True))
        assert _ha, 'Missing casmi26-v147-a100-assets!'
        _dn_a100 = _dn_Path(_ha[0]).parent
    if str(_dn_a100) not in _dn_sys.path:
        _dn_sys.path.insert(0, str(_dn_a100))

    _dn_gdir = _dn_Path(str(globals().get('_V145_GOLD_DIR') or ''))
    if not (_dn_gdir / 'backbone10_multispec_swa_fp16.pt').is_file():
        _h = sorted(_dn_glob.glob('/kaggle/input/**/backbone10_multispec_swa_fp16.pt', recursive=True))
        assert _h, 'Missing casmi26-v145-all-assets!'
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

    import denovo_disagreement_court_v149 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v149(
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
        regioxl_scores=globals().get('_V149_INVGEN_SCORES') or {{}},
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
        site_dir=globals().get('_V134_SITE_DIR'),
        xargs=globals().get('_V134_XARGS', ()),
    )
    print('[FINAL-AUDIT-{tag_prefix}-DENOVO]', _dn_json.dumps(_dn_aud, default=str), flush=True)
    if not _dn_is_rr:
        assert (
            _dn_aud.get('status') in ('dryrun_smoke_ok', 'applied')
            and _dn_aud.get('gen_mols', 0) >= 1
            and len(_dn_aud.get('backbones_used') or []) >= 4
            and _dn_aud.get('r1_changed', 0) == 0
        ), f'v149 denovo smoke fail: {{_dn_aud}}'
except Exception as _dn_e:
    import os as _dn_oe, traceback as _dn_tb
    _dn_tb.print_exc()
    print('[FINAL-AUDIT-{tag_prefix}-DENOVO] fallback unchanged:', repr(_dn_e)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def build_arm(
    base_nb: dict,
    base_meta: dict,
    cell7_patched: str,
    account: str,
    slug: str,
    title: str,
    tag_prefix: str,
    summary_md: str,
    meta_cfg: dict,
    use_stage_d: bool,
    use_denovo: bool,
    denovo_allow_r1: bool,
) -> Path:
    nb = copy.deepcopy(base_nb)
    nb.get("metadata", {}).pop("kaggle", None)

    c0_old = "".join(nb["cells"][0]["source"])
    nb["cells"][0]["source"] = f"# {title}\n\n{summary_md}\n\n---\n\n{c0_old}".splitlines(keepends=True)
    nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)
    nb["cells"][41]["source"] = patch_cell41_with_invgen_3p("".join(nb["cells"][41]["source"]), tag_prefix).splitlines(keepends=True)

    c_proof = copy.deepcopy(nb["cells"][44])
    extra = [_code_cell(make_cell42_bayesian_meta(tag_prefix, meta_cfg))]
    if use_stage_d:
        extra.append(_code_cell(make_cell_stage_d(tag_prefix)))
    if use_denovo:
        extra.append(_code_cell(make_cell_denovo_v149(tag_prefix, allow_r1=denovo_allow_r1)))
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
    for bad in ("casmi26-extlib2", "dreamsfp_d2_np_ext_wise80_delta.pt", "dreamsfp_d2_np_ext_full_wise80_delta.pt"):
        assert bad not in full_txt, f"BANNED token {bad} in {slug}"

    pfx = "tj" if account == "thomasjones98" else "jh"
    out_dir = SCR / f"{pfx}_push_{slug.replace('casmi26-', '').replace('-', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_out = out_dir / f"{slug}.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    kb = nb_out.stat().st_size / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.1f} KB >= 1024 KB!"

    ds = list(base_meta["dataset_sources"])
    if A100_DS not in ds:
        ds.append(A100_DS)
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
    print(f"[build_v149] PASS {account}/{slug} | {kb:.1f} KB | cells={len(nb['cells'])} | ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v149d_mode", choices=("safe_pos_lock", "bold_pos_neg"), default="safe_pos_lock")
    args = ap.parse_args()

    base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))

    # Arm 1: TJ v149a — Clean 3-Paradigm Bayesian Balanced Rocket (`+0.022 ZL117, +0.036 EXPA, +0.093 ZL101_NEG`, 80% prec!)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v149a-3p-bayesian-gold-ms0",
        title="CASMI26 v149a 3P Bayesian Gold ms0",
        tag_prefix="V149A",
        summary_md=(
            "> **Day-7 Arm #1 (`v149a` Clean 3-Paradigm Bayesian Gold)**: `#1 v146d` + **3-Model Inverse Generative Court (`B10_MultiSpec + Arm2_Latent_T6 + Arm4_GARL`, stereo-stripped, FP32 Fourier)** "
            "+ **3-Paradigm Continuous Bayesian Fusion** (`POS a=.35,b=.15,m=.20,ag=.65`; `NEG a=.40,b=.35,m=.10,ag=.60`; `LOTUS 151,885` fix; `CF3/CF5`). "
            "Zero-leakage `368`-mol proof: `+0.0220` ZL117, `+0.0363` EXPA, **`+0.0933` ZL101_NEG** (`80.0%` precision)!"
        ),
        meta_cfg=dict(
            fusion_mode="3p_bayesian", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            a_fw_pos=0.35, b_inv_pos=0.15, r1_margin_pos=0.20, agree_pos_min=0.65,
            a_fw_neg=0.40, b_inv_neg=0.35, r1_margin_neg=0.10, agree_neg_min=0.60,
            pos_r1_cap=120, neg_r1_cap=60, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d=False, use_denovo=False, denovo_allow_r1=False,
    )

    # Arm 2: JH v149b — Full-Bayesian 3P (`+0.0265 ZL117, +0.0363 EXPA, +0.1050 ZL101_NEG`) + Batched B=8 5-BB De Novo R2/R3!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v149b-3p-fullbay-denovo-ms0",
        title="CASMI26 v149b 3P FullBay DeNovo ms0",
        tag_prefix="V149B",
        summary_md=(
            "> **Day-7 Arm #2 (`v149b` Full-Bayesian 3P + Batched 5-BB De Novo R2/R3)**: `3P_FullBay` POS (`a=.35,b=.15,m=.05`) "
            "+ `3P_NEG_Full` NEG (`a=.40,b=.40,m=.05` -> **`+0.1050` ZL101_NEG**!) + **Batched (`B=8`) 5-BB A100 De Novo + Johnny's Two-Sided Embedding-Median** (`R2 weak / R3 nonweak`)."
        ),
        meta_cfg=dict(
            fusion_mode="3p_bayesian", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            a_fw_pos=0.35, b_inv_pos=0.15, r1_margin_pos=0.05, agree_pos_min=0.0,
            a_fw_neg=0.40, b_inv_neg=0.40, r1_margin_neg=0.05, agree_neg_min=0.0,
            pos_r1_cap=120, neg_r1_cap=65, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d=False, use_denovo=True, denovo_allow_r1=False,
    )

    # Arm 3: TJ v149c — Full `#1` Rocket: `3P_FullBay` POS + `3P_NEG_Bold` (`+0.1225` ZL101_NEG!) + Stage-D Outsider Rescue + De Novo `@R1`!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v149c-3p-rocket-staged-r1-ms0",
        title="CASMI26 v149c 3P Rocket StageD R1 ms0",
        tag_prefix="V149C",
        summary_md=(
            "> **Day-7 Arm #3 (`v149c` Full `#1` Rocket)**: `3P_FullBay` POS (`+0.0265` ZL117, `+0.0363` EXPA) "
            "+ `3P_NEG_Bold` NEG (`a=.45,b=.40,m=.00` -> **`+0.1225` ZL101_NEG**!) + **Stage-D Collapsed-Top25 Unanimous 3-Paradigm Outsider Rescue** "
            "(`+0.0103` ZL104_NEG `100%` prec) + **Batched 5-BB A100 De Novo `@R1` Two-Sided Dark-Matter Court**!"
        ),
        meta_cfg=dict(
            fusion_mode="3p_bayesian", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            a_fw_pos=0.35, b_inv_pos=0.15, r1_margin_pos=0.05, agree_pos_min=0.0,
            a_fw_neg=0.45, b_inv_neg=0.40, r1_margin_neg=0.00, agree_neg_min=0.0,
            pos_r1_cap=120, neg_r1_cap=75, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d=True, use_denovo=True, denovo_allow_r1=True,
    )

    # Arm 4: JH v149d — Adaptive Shield / Bold Arm (tuned after TJ v148a live Public LB!)
    if args.v149d_mode == "safe_pos_lock":
        d_slug = "casmi26-v149d-3p-negr1-staged-ms0"
        d_title = "CASMI26 v149d 3P NegR1 StageD ms0"
        d_md = (
            "> **Day-7 Arm #4 (`v149d` Zero-POS-R1-Risk Shield)**: POS R1-locked (`pos_r1_cap=0`) + Full `3P_NEG_Full` NEG (`+0.1050` ZL101_NEG!) "
            "+ Universal 3P `R2-25` + `CF3/CF5` + **Stage-D 3-Paradigm Outsider Rescue** + Batched 5-BB De Novo `R2/R3`."
        )
        d_cfg = dict(
            fusion_mode="3p_bayesian", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            a_fw_pos=0.35, b_inv_pos=0.15, r1_margin_pos=0.20, agree_pos_min=0.65,
            a_fw_neg=0.40, b_inv_neg=0.40, r1_margin_neg=0.05, agree_neg_min=0.0,
            pos_r1_cap=0, neg_r1_cap=65, enable_cf_rescue=True, cf_cap=20,
        )
    else:
        d_slug = "casmi26-v149d-3p-bold-posneg-ms0"
        d_title = "CASMI26 v149d 3P Bold PosNeg ms0"
        d_md = (
            "> **Day-7 Arm #4 (`v149d` Bold 3P Pos+Neg Frontier)**: Amplified `3P_Strong` POS (`a=.40,b=.16,m=.10,ag=.60`, `+0.0397` EXPA!) "
            "+ `3P_NEG_Bold` (`+0.1225` ZL101_NEG!) + **Stage-D 3-Paradigm Outsider Rescue** + Batched 5-BB De Novo `R2/R3`."
        )
        d_cfg = dict(
            fusion_mode="3p_bayesian", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            a_fw_pos=0.40, b_inv_pos=0.16, r1_margin_pos=0.10, agree_pos_min=0.60,
            a_fw_neg=0.45, b_inv_neg=0.40, r1_margin_neg=0.00, agree_neg_min=0.0,
            pos_r1_cap=120, neg_r1_cap=75, enable_cf_rescue=True, cf_cap=20,
        )
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug=d_slug, title=d_title, tag_prefix="V149D",
        summary_md=d_md, meta_cfg=d_cfg,
        use_stage_d=True, use_denovo=True, denovo_allow_r1=False,
    )

    # Arm 5: TJ v149e — Direct Surgical Evolution of Live `0.537` `v148a` (`cont_s1_margin` + 3-Model InvGen + LOTUS-152K + Stage-D!)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v149e-v148-invgen-staged-ms0",
        title="CASMI26 v149e v148 InvGen StageD ms0",
        tag_prefix="V149E",
        summary_md=(
            "> **Day-7 Arm #5 (`v149e` Direct `0.537` `v148a` Evolution)**: Preserves `v148a`'s live-proven `0.537` "
            "`cont_s1_margin` OPEN R1 formula, upgrading ONLY with `LOTUS 151,885` fix + **3-Model Stereo-Stripped "
            "Inverse Generative `INV_PRO` (`B10_MultiSpec + Arm2_Latent_T6 + Arm4_GARL`)** (`w_fw_pos=0.50`, `w_fw_neg=0.85`, "
            "`fw_gap_min=0.60`, `agree=0.65`) + **Stage-D 3-Paradigm Outsider Rescue**!"
        ),
        meta_cfg=dict(
            fusion_mode="cont_s1_margin", w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            w_fw_pos=0.50, w_fw_neg=0.85, fw_gap_min=0.60, agree_frac_min=0.65, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=65, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d=True, use_denovo=False, denovo_allow_r1=False,
    )


if __name__ == "__main__":
    main()
