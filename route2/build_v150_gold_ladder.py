#!/usr/bin/env python3
"""Master Day-8 `v150` Strict 1-Variable-at-a-Time Gold Ladder Builder anchored 100% to Live `0.537` `v148a`!

ALL 5 ARMS share these HARD INVARIANTS (learned from Day-7 `v149` forensic post-mortem):
  1. `s1_gap = max(0.0, s1_z[0] - s1_z[j])` ALWAYS FLOORED AT 0 (NEVER reverts `V66AG` late stages!).
  2. `agree_frac_min >= 0.75` and `fw_gap_min >= 0.68` ALWAYS enforced across balanced orthogonal voters!
  3. ZERO raw un-centered `INVGEN` (`log p(SMILES|spec)`): ONLY zero-prior-bias Forward Physics (`FW`),
     `cosmorin NEON-8` (`CC0-1.0`, `train.parquet`-only!), and (on `v150d` ONLY) Exact Bayesian `PMI`-debiased
     `Arm2_Latent_T6 + Arm4_GARL + B10_MultiSpec` (`alpha_pmi = 0.70`).
  4. `use_lotus_norg=False` (`lotus_keys = 0`) matching live `0.537` `v148a` 100% identically!
  5. Cell 18 `119`-row NIST filter intact, Cell 0 full contributor credits (incl. `cosmorin` CC0-1.0!),
     `FROZEN_B64` byte-identical, `ms = 0`, `tot = 25 <= 25`, `< 1024 KB`, zero live dataset mutations!

Strict 1-Variable-at-a-Time Factorial Ladder:
  1. `TJ v150a` (`casmi26-v150a-v148-neon8-stagea-ms0`): EXACT `0.537` `v148a` Stage B/C + `NEON-8` Stage A (`R2-25`) ONLY!
  2. `TJ v150b` (`casmi26-v150b-v148-neon8-openr1-ms0`): `v150a` + `NEON-8` 4-Family inside Stage B `OPEN R1` + dual-pol `fwn_d` + `Parallax` shield!
  3. `JH v150c` (`casmi26-v150c-v148-denovo5bb-r2r3-ms0`): EXACT `0.537` `v148a` + Batched (`B=8`) 5-BB A100 De Novo (`R2/R3`, R1 locked)!
  4. `TJ v150d` (`casmi26-v150d-v148-neon8-pmi3c-ms0`):  `v150b` + `PMI`-Debiased `Arm2/Arm4/B10` (`alpha = 0.70`) 3-Court Super-Jury!
  5. `JH v150e` (`casmi26-v150e-v148-neon8-staged-ms0`): `v150b` (pure FW + `NEON-8`) + Pure-Forward+`NEON-8` Stage-D Outsider Rescue (`R2 NEG / R3 POS`)!

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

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
NEON_DS = "cosmorin/casmi26-neon-3neural-scorers"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route2.build_v148a_conts1_gold import (
    patch_cell7_runner_readonly_export,
    patch_cell41_export_swaps_and_b8_neg,
)
from route2.build_v149_gold_ladder import make_cell_denovo_v149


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


def patch_cell41_swapped_only(cell41_src: str) -> str:
    """Keep `#1` `v146d` Cell 41 100% intact + export `_V147_C41_SWAPPED_MIDS` (no raw Arm4 NEG scoring)."""
    target = "    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))"
    assert target in cell41_src, "Could not locate audit['changed'] in Cell 41"
    return cell41_src.replace(
        target,
        "    g['_V147_C41_SWAPPED_MIDS'] = set(picks.keys())\n" + target,
        1,
    )


def make_cell_neon8_scorer(tag_prefix: str) -> str:
    sha_n, z_n = _pack_py_module(ROOT / "route2/v150_neon8_kaggle_scorer.py")
    return f"""# ===== Cell (`{tag_prefix}`): Read-Only `cosmorin` NEON-8 Scorer (CC0-1.0, 8 Zero-Prior-Bias Architectures, `~3-6m` T4!) =====
try:
    import base64 as _n8_b64, hashlib as _n8_h, importlib as _n8_imp, json as _n8_json, os as _n8_os, sys as _n8_sys, zlib as _n8_z
    from pathlib import Path as _n8_P
    import pandas as _n8_pd

    _n8_src = _n8_z.decompress(_n8_b64.b64decode({z_n!r})).decode('utf-8')
    assert _n8_h.sha256(_n8_src.encode('utf-8')).hexdigest() == {sha_n!r}, 'v150_neon8_kaggle_scorer hash mismatch!'
    (_n8_P('/kaggle/working') / 'v150_neon8_kaggle_scorer.py').write_text(_n8_src, encoding='utf-8')
    if '/kaggle/working' not in _n8_sys.path:
        _n8_sys.path.insert(0, '/kaggle/working')

    _n8_rr = bool(_n8_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _n8_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _n8_os.path.isfile(_n8_tpq):
        _n8_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    _n8_sub = _n8_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _n8_req = {{}}
    for _m, _s in zip(_n8_sub['molecule_id'].astype(str), _n8_sub['smiles']):
        _L = [t.strip() for t in str(_s).split(';') if t.strip()][:25]
        if len(_L) >= 3 and _L[0] not in ('', 'C', 'CC', 'CCC'):
            _n8_req[_m] = _L

    _n8_lm = {{}}
    _n8_evp = _n8_P('/kaggle/working/frozen_candidate_evidence.parquet')
    if _n8_evp.is_file():
        try:
            _ev = _n8_pd.read_parquet(_n8_evp, columns=['molecule_id', 'library_max'])
            for _m, _v in _ev.itertuples(index=False):
                if _n8_pd.notna(_v):
                    _fv = float(_v)
                    if _fv > _n8_lm.get(str(_m), 0.0):
                        _n8_lm[str(_m)] = _fv
        except Exception:
            pass
    for _lg in (globals().get('LIB_MAX'), (globals().get('_V136_CELL36_STATE') or {{}}).get('lib_max')):
        if isinstance(_lg, dict):
            for _k, _v in _lg.items():
                try:
                    _fv = float(_v)
                    if _fv > _n8_lm.get(str(_k), 0.0):
                        _n8_lm[str(_k)] = _fv
                except Exception:
                    pass

    import v150_neon8_kaggle_scorer as _n8_mod
    _n8_imp.reload(_n8_mod)
    _n8_pm, _n8_fam, _n8_aud = _n8_mod.score_test_neon8_v150(
        test_pq=_n8_tpq,
        cands_by_mid=_n8_req,
        input_root='/kaggle/input',
        lib_max_map=_n8_lm,
        lib_shield_tau=0.80,
        is_rerun=_n8_rr,
    )
    globals()['_V150_NEON8_PER_MODEL'] = _n8_pm
    globals()['_V150_NEON8_4FAM'] = _n8_fam
    print('[AUDIT-{tag_prefix}-NEON8]', _n8_json.dumps(_n8_aud), flush=True)
    if not _n8_rr:
        assert _n8_aud.get('all_eight_self_ok') is True and len(_n8_pm) == 8, f'NEON8 smoke fail: {{_n8_aud}}'
except Exception as _n8_e:
    import os as _n8_oe, traceback as _n8_tb
    _n8_tb.print_exc()
    print('[AUDIT-{tag_prefix}-NEON8] fallback empty:', repr(_n8_e)[:200], flush=True)
    if not (bool(_n8_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_pmi_invgen(tag_prefix: str, alpha_pmi: float = 0.70) -> str:
    sha_inv, z_inv = _pack_py_module(ROOT / "route2/v149_invgen_3p_scorer.py")
    sha_pmi, z_pmi = _pack_py_module(ROOT / "route2/v150_pmi_invgen_scorer.py")
    return f"""# ===== Cell (`{tag_prefix}`): Exact Bayesian PMI-Debiased Inverse Generative (`alpha={alpha_pmi}`, `Arm2_T6 + Arm4_GARL + B10`, FP32 Fourier!) =====
try:
    import base64 as _p_b64, glob as _p_glob, hashlib as _p_h, importlib as _p_imp, json as _p_json, os as _p_os, sys as _p_sys, zlib as _p_z
    from pathlib import Path as _p_P
    import pandas as _p_pd

    _s1 = _p_z.decompress(_p_b64.b64decode({z_inv!r})).decode('utf-8')
    assert _p_h.sha256(_s1.encode('utf-8')).hexdigest() == {sha_inv!r}, 'v149_invgen hash mismatch!'
    (_p_P('/kaggle/working') / 'v149_invgen_3p_scorer.py').write_text(_s1, encoding='utf-8')

    _s2 = _p_z.decompress(_p_b64.b64decode({z_pmi!r})).decode('utf-8')
    assert _p_h.sha256(_s2.encode('utf-8')).hexdigest() == {sha_pmi!r}, 'v150_pmi hash mismatch!'
    (_p_P('/kaggle/working') / 'v150_pmi_invgen_scorer.py').write_text(_s2, encoding='utf-8')
    if '/kaggle/working' not in _p_sys.path:
        _p_sys.path.insert(0, '/kaggle/working')

    _p_h1 = sorted(_p_glob.glob('/kaggle/input/**/arm4_b8_garl_best_fp16.pt', recursive=True))
    assert _p_h1, 'Missing A100 arm4 checkpoint!'
    _p_a100 = str(_p_P(_p_h1[0]).parent)
    globals()['_V147_A100_DIR'] = _p_a100

    _p_h2 = sorted(_p_glob.glob('/kaggle/input/**/backbone10_multispec_swa_fp16.pt', recursive=True))
    assert _p_h2, 'Missing B10 checkpoint!'
    _p_gdir = str(_p_P(_p_h2[0]).parent)
    globals()['_V145_GOLD_DIR'] = _p_gdir

    _p_rr = bool(_p_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _p_tpq = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
    if not _p_os.path.isfile(_p_tpq):
        _p_tpq = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'

    _p_sub = _p_pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _p_req = {{}}
    for _m, _s in zip(_p_sub['molecule_id'].astype(str), _p_sub['smiles']):
        _L = [t.strip() for t in str(_s).split(';') if t.strip()][:25]
        if len(_L) >= 2 and _L[0] not in ('', 'C', 'CC', 'CCC'):
            _p_req[_m] = _L

    _p_lm = {{}}
    _p_evp = _p_P('/kaggle/working/frozen_candidate_evidence.parquet')
    if _p_evp.is_file():
        try:
            _ev = _p_pd.read_parquet(_p_evp, columns=['molecule_id', 'library_max'])
            for _m, _v in _ev.itertuples(index=False):
                if _p_pd.notna(_v):
                    _fv = float(_v)
                    if _fv > _p_lm.get(str(_m), 0.0):
                        _p_lm[str(_m)] = _fv
        except Exception:
            pass

    import v150_pmi_invgen_scorer as _p_mod
    _p_imp.reload(_p_mod)
    _p_sc, _p_pm, _p_aud = _p_mod.score_test_pmi_invgen_v150(
        test_pq=_p_tpq,
        cands_by_mid=_p_req,
        assets_dir=_p_gdir,
        a100_assets_dir=_p_a100,
        alpha_pmi={alpha_pmi!r},
        lib_max_map=_p_lm,
        lib_shield_tau=0.80,
        is_rerun=_p_rr,
        batch_size=32,
        budget_s=540.0 if _p_rr else 240.0,
    )
    globals()['_V150_PMI_INVGEN_SCORES'] = _p_sc
    print('[AUDIT-{tag_prefix}-PMI-INVGEN]', _p_json.dumps(_p_aud), flush=True)
    if not _p_rr:
        assert _p_aud.get('status') == 'ok' and _p_aud.get('scored_mols', 0) >= 1, f'PMI smoke fail: {{_p_aud}}'
        for _mk in ('arm2', 'arm4', 'b10'):
            assert abs(float((_p_aud.get('fourier_max') or {{}}).get(_mk, 0.0)) - 62831.8594) < 0.1, f'Fourier drift {{_mk}}: {{_p_aud}}'
except Exception as _p_e:
    import os as _p_oe, traceback as _p_tb
    _p_tb.print_exc()
    print('[AUDIT-{tag_prefix}-PMI-INVGEN] fallback empty:', repr(_p_e)[:200], flush=True)
    if not (bool(_p_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_v150_meta(tag_prefix: str, meta_cfg: dict) -> str:
    sha_m, z_m = _pack_py_module(ROOT / "route2/v150_cont_s1_meta_fusion.py")
    kw_lines = ",\n        ".join(f"{k}={v!r}" for k, v in meta_cfg.items())
    return f"""# ===== Cell (`{tag_prefix}`): Strict-Floor `v150` CONT_S1 Meta-Fusion (`s1_gap >= 0` Floored, `agree >= 0.75`, Anchored to Live `0.537` `v148a`!) =====
try:
    import base64 as _m_b64, hashlib as _m_h, importlib as _m_imp, os as _m_os, sys as _m_sys, zlib as _m_z
    from pathlib import Path as _m_P

    _m_src = _m_z.decompress(_m_b64.b64decode({z_m!r})).decode('utf-8')
    assert _m_h.sha256(_m_src.encode('utf-8')).hexdigest() == {sha_m!r}, 'v150_cont_s1_meta_fusion hash mismatch!'
    (_m_P('/kaggle/working') / 'v150_cont_s1_meta_fusion.py').write_text(_m_src, encoding='utf-8')
    if '/kaggle/working' not in _m_sys.path:
        _m_sys.path.insert(0, '/kaggle/working')
    import v150_cont_s1_meta_fusion as _v150_meta
    _m_imp.reload(_v150_meta)
    _v150_aud = _v150_meta.run_v150_cont_s1_meta_fusion(
        work='/kaggle/working',
        g=globals(),
        input_root='/kaggle/input',
        {kw_lines},
        tag='AUDIT-{tag_prefix}-CONTS1-META',
    )
    if not (bool(_m_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _v150_aud['stats'].get('e1_cont_mols', 0) >= 1, f'e1_cont missing: {{_v150_aud}}'
except Exception as _m_e:
    import os as _m_oe, traceback as _m_tb
    _m_tb.print_exc()
    print('[AUDIT-{tag_prefix}-CONTS1-META] fallback unchanged:', repr(_m_e)[:200], flush=True)
    if not (bool(_m_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_cell_stage_d_pure(tag_prefix: str) -> str:
    sha_o, z_o = _pack_py_module(ROOT / "route2/v150_outsider_rescue_pure.py")
    return f"""# ===== Stage-D (`{tag_prefix}`): Pure-Forward (`C2MS-v6 + V10-v2`) + `NEON-8` Collapsed-Top25 Outsider Rescue (`R2 NEG / R3 POS`, ZERO Raw INVGEN!) =====
try:
    import base64 as _od_b64, glob as _od_glob, hashlib as _od_h, importlib as _od_imp, os as _od_os, sys as _od_sys, zlib as _od_z
    from pathlib import Path as _od_P

    _od_src = _od_z.decompress(_od_b64.b64decode({z_o!r})).decode('utf-8')
    assert _od_h.sha256(_od_src.encode('utf-8')).hexdigest() == {sha_o!r}, 'v150_outsider_rescue_pure hash mismatch!'
    (_od_P('/kaggle/working') / 'v150_outsider_rescue_pure.py').write_text(_od_src, encoding='utf-8')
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

    import v150_outsider_rescue_pure as _od_mod
    _od_imp.reload(_od_mod)
    _od_aud = _od_mod.run_v150_outsider_rescue_pure(
        work='/kaggle/working',
        test_pq=_od_tpq,
        assets_dir=_od_gdir,
        v149_assets_dir=_od_gdir,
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
        tag='AUDIT-{tag_prefix}-OUTSIDER-PURE',
    )
    if not (bool(_od_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        assert _od_aud.get('status') in ('dryrun_smoke_ok', 'applied') and _od_aud.get('scored_mols', 0) >= 1 and _od_aud.get('neon8_used'), f'Stage-D Pure smoke fail: {{_od_aud}}'
except Exception as _od_e:
    import os as _od_oe, traceback as _od_tb
    _od_tb.print_exc()
    print('[AUDIT-{tag_prefix}-OUTSIDER-PURE] fallback unchanged:', repr(_od_e)[:200], flush=True)
    if not (bool(_od_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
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
    ds_mode: str,  # 'v150_uni_neon', 'v145_v147', 'v145_neon'
    use_b8_cell41: bool,
    use_neon8_cell: bool,
    use_pmi_cell: bool,
    meta_cfg: dict,
    use_stage_d_pure: bool,
    use_denovo: bool,
) -> Path:
    nb = copy.deepcopy(base_nb)
    nb.get("metadata", {}).pop("kaggle", None)

    c0_old = "".join(nb["cells"][0]["source"])
    neon_credit = (
        "\n- **cosmorin** (`cosmorin/casmi26-neon-3neural-scorers`, `CC0-1.0`): 8 strictly `train.parquet`-trained "
        "orthogonal neural scorers (`EM-FPFormer`, `SpecConvResNet`, `CrossAttn-SpecMol v3`, `IsoSet-CrossAttn v2`, "
        "`MolGraph-2D v2`, `AtomPeak-Bridge v1`, `FragDiff-EMFormer v2`, `FragDiff-Bridge v1`).\n"
    ) if use_neon8_cell else ""
    nb["cells"][0]["source"] = f"# {title}\n\n{summary_md}{neon_credit}\n---\n\n{c0_old}".splitlines(keepends=True)
    nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)

    c41_orig = "".join(nb["cells"][41]["source"])
    if use_b8_cell41:
        nb["cells"][41]["source"] = patch_cell41_export_swaps_and_b8_neg(c41_orig).splitlines(keepends=True)
    else:
        nb["cells"][41]["source"] = patch_cell41_swapped_only(c41_orig).splitlines(keepends=True)

    c_proof = copy.deepcopy(nb["cells"][44])
    extra = []
    if use_neon8_cell:
        extra.append(_code_cell(make_cell_neon8_scorer(tag_prefix)))
    if use_pmi_cell:
        extra.append(_code_cell(make_cell_pmi_invgen(tag_prefix, alpha_pmi=0.70)))
    extra.append(_code_cell(make_cell_v150_meta(tag_prefix, meta_cfg)))
    if use_stage_d_pure:
        extra.append(_code_cell(make_cell_stage_d_pure(tag_prefix)))
    if use_denovo:
        extra.append(_code_cell(make_cell_denovo_v149(tag_prefix, allow_r1=False)))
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

    ds = [d for d in base_meta["dataset_sources"] if d not in (V145_DS, V147_DS, V150_UNI_DS, NEON_DS)]
    if ds_mode == "v150_uni_neon":
        ds.extend([V150_UNI_DS, NEON_DS])
    elif ds_mode == "v145_v147":
        ds.extend([V145_DS, V147_DS])
    elif ds_mode == "v145_neon":
        ds.extend([V145_DS, NEON_DS])
    else:
        raise ValueError(ds_mode)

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
    print(f"[build_v150] PASS {account}/{slug} | {kb:.1f} KB | cells={len(nb['cells'])} | ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)} | mode={ds_mode}")
    return out_dir


def main() -> None:
    base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))

    # Arm 1: TJ v150a — ZERO-R1-RISK SILVER LOCK!
    # EXACT live 0.537 v148a Stage B & C + ONLY `cosmorin NEON-8` upgraded Stage A (`R2-25` 15-Arch)!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v150a-v148-neon8-stagea-ms0",
        title="CASMI26 v150a v148 NEON8 StageA ms0",
        tag_prefix="V150A",
        summary_md=(
            "> **Day-8 Arm #1 (`v150a` Strict 1-Variable Silver Lock)**: **EXACT live `0.537` `v148a`** Stage B (`OPEN R1`) & Stage C (`CF3/CF5`) "
            "(100% identical R1 logic, `s1_gap >= 0` floored, `agree >= 0.75`, `lotus = 0`), changing **ONLY Stage A (`R2-25`)** "
            "from 7-model to **15-Architecture (`FW-7 + cosmorin NEON-8`)**."
        ),
        ds_mode="v150_uni_neon",
        use_b8_cell41=True,
        use_neon8_cell=True,
        use_pmi_cell=False,
        meta_cfg=dict(
            w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            use_neon_stage_a=True, use_neon_stage_b=False, use_pmi_invgen=False,
            include_dualpol_fwn=False, shield_parallax=False, use_lotus_norg=False,
            w_neon_pos_a=0.50, w_neon_neg_a=0.55,
            w_fw_pos=0.42, w_fw_neg=0.65, fw_gap_min=0.70, agree_frac_min=0.75, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=35, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d_pure=False,
        use_denovo=False,
    )

    # Arm 2: TJ v150b — PRIMARY GOLD SHOT (`v148a + NEON-8` 4-Family in Stage A & Stage B OPEN R1!)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v150b-v148-neon8-openr1-ms0",
        title="CASMI26 v150b v148 NEON8 OpenR1 ms0",
        tag_prefix="V150B",
        summary_md=(
            "> **Day-8 Arm #2 (`v150b` Primary Gold Shot — 14-Arch Zero-Prior-Bias `CONT_S1 OPEN R1`)**: Upgrades `v150a` by plugging "
            "`cosmorin NEON-8` (4 balanced architectural families: `FP/Conv`, `FragDiff`, `MolGraph+AtomPeak`, `CrossAttn+IsoSet`; "
            "NEG-focused `0.8915` on 0%-overlap `EXT_NEG_109`!) + dual-pol `fwn_d` + `Spectral Parallax` shield directly into "
            "`v148a`'s strict-floor (`s1_gap >= 0`, `agree >= 0.75`) `CONT_S1 OPEN R1` (`0.0% AdvFP` on `EXPA_GNPS150`!)."
        ),
        ds_mode="v150_uni_neon",
        use_b8_cell41=False,
        use_neon8_cell=True,
        use_pmi_cell=False,
        meta_cfg=dict(
            w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            use_neon_stage_a=True, use_neon_stage_b=True, use_pmi_invgen=False,
            include_dualpol_fwn=True, shield_parallax=True, use_lotus_norg=False,
            w_neon_pos_a=0.50, w_neon_neg_a=0.55, w_neon_pos_b=0.50, w_neon_neg_b=0.55,
            w_fw_pos=0.45, w_fw_neg=0.65, fw_gap_min=0.68, agree_frac_min=0.75, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=35, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d_pure=False,
        use_denovo=False,
    )

    # Arm 3: JH v150c — CLEAN 1-VARIABLE LIVE LB TEST OF BATCHED 5-BB A100 DE NOVO (`R2/R3`, R1 LOCKED!) ON EXACT `0.537` `v148a`!
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v150c-v148-denovo5bb-r2r3-ms0",
        title="CASMI26 v150c v148 DeNovo5BB R2R3 ms0",
        tag_prefix="V150C",
        summary_md=(
            "> **Day-8 Arm #3 (`v150c` Clean 1-Variable A100 *De Novo* Isolation)**: **100% EXACT live `0.537` `v148a`** Stage A/B/C "
            "(all `v150` flags OFF!) + **ONLY Batched (`B=8`) 5-Backbone A100 *De Novo* + Johnny's Two-Sided Embedding-Median Court** "
            "(`R2 weak / R3 nonweak`, R1 100% locked!). Cleanly measures true Dark-Matter *de novo* gain on top of `0.537`."
        ),
        ds_mode="v145_v147",
        use_b8_cell41=True,
        use_neon8_cell=False,
        use_pmi_cell=False,
        meta_cfg=dict(
            w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            use_neon_stage_a=False, use_neon_stage_b=False, use_pmi_invgen=False,
            include_dualpol_fwn=False, shield_parallax=False, use_lotus_norg=False,
            w_fw_pos=0.42, w_fw_neg=0.65, fw_gap_min=0.70, agree_frac_min=0.75, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=35, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d_pure=False,
        use_denovo=True,
    )

    # Arm 4: TJ v150d — 3-COURT ORTHOGONAL SUPER-JURY (`v150b` + Exact Bayesian `PMI`-Debiased `Arm2/Arm4/B10`, `alpha=0.70`!)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="thomasjones98",
        slug="casmi26-v150d-v148-neon8-pmi3c-ms0",
        title="CASMI26 v150d v148 NEON8 PMI3C ms0",
        tag_prefix="V150D",
        summary_md=(
            "> **Day-8 Arm #4 (`v150d` 3-Court Orthogonal Super-Jury — `FW + NEON-8 + PMI-INV`)**: Identical to `v150b` + **ONLY** "
            "Exact Bayesian `PMI`-Debiased Inverse Generative (`log p(SMILES|MS2) - 0.70*log p(SMILES|null_MS2)` across `Arm2_T6 + Arm4 + B10`; "
            "cancels `p_train(SMILES)` bias -> `0.8547` on 0%-overlap `EXPA_GNPS150` [`0.0% AdvFP`] & **`0.9442` on 0%-overlap `EXT_NEG_109`**!)."
        ),
        ds_mode="v150_uni_neon",
        use_b8_cell41=False,
        use_neon8_cell=True,
        use_pmi_cell=True,
        meta_cfg=dict(
            w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            use_neon_stage_a=True, use_neon_stage_b=True, use_pmi_invgen=True,
            include_dualpol_fwn=True, shield_parallax=True, use_lotus_norg=False,
            w_neon_pos_a=0.50, w_neon_neg_a=0.55, w_neon_pos_b=0.50, w_neon_neg_b=0.55,
            w_pmi_pos=0.20, w_pmi_neg=0.30,
            w_fw_pos=0.45, w_fw_neg=0.65, fw_gap_min=0.68, agree_frac_min=0.75, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=35, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d_pure=False,
        use_denovo=False,
    )

    # Arm 5: JH v150e — `v150b` (Pure Zero-Prior-Bias `FW + NEON-8`) + Pure Stage-D Outsider Rescue (`#26..#60` + `PubChem`, ZERO raw INVGEN!)
    build_arm(
        base_nb, base_meta, cell7_patched,
        account="johnnyhyland",
        slug="casmi26-v150e-v148-neon8-staged-ms0",
        title="CASMI26 v150e v148 NEON8 StageD ms0",
        tag_prefix="V150E",
        summary_md=(
            "> **Day-8 Arm #5 (`v150e` Pure `FW + NEON-8` + Pure Stage-D Outsider Rescue)**: Identical to `v150b` (strict-floor `s1_gap >= 0`, "
            "`agree >= 0.75`, 100% zero-prior-bias `FW + NEON-8`) + **ONLY Pure-Forward (`C2MS-v6 + V10-v2`) + `NEON-8` Stage-D Collapsed-Top25 "
            "Outsider Rescue** (`#26..#60` + `outsider_evidence.parquet`, `3/3` unanimous, `R2 NEG / R3 POS`, R1-locked, ZERO raw INVGEN!)."
        ),
        ds_mode="v145_neon",
        use_b8_cell41=False,
        use_neon8_cell=True,
        use_pmi_cell=False,
        meta_cfg=dict(
            w_log_r225=0.31, lib_guard=0.80, enable_open_r1=True,
            use_neon_stage_a=True, use_neon_stage_b=True, use_pmi_invgen=False,
            include_dualpol_fwn=True, shield_parallax=True, use_lotus_norg=False,
            w_neon_pos_a=0.50, w_neon_neg_a=0.55, w_neon_pos_b=0.50, w_neon_neg_b=0.55,
            w_fw_pos=0.45, w_fw_neg=0.65, fw_gap_min=0.68, agree_frac_min=0.75, net_min=0.05,
            pos_r1_cap=120, neg_r1_cap=35, enable_cf_rescue=True, cf_cap=20,
        ),
        use_stage_d_pure=True,
        use_denovo=False,
    )


if __name__ == "__main__":
    main()
