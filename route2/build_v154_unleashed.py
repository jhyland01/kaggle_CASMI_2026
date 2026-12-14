#!/usr/bin/env python3
"""Final-Slot `#5` `v154` Unleashed Dual-T4 De Novo Notebook Builder on Proven `#1` `v151a` Bedrock!

Builds `casmi26-v154-v151a-unleashed-dn-ms0` for BOTH `thomasjones98` (`tj_push_*`)
and `johnnyhyland` (`jh_push_*`) on exact existing mounted datasets (`ds=24, ks=1, ms=0, tot=25`,
ZERO dataset upload required!):
  - Bedrock: Proven `#1` Top-2 hidden-decimal `v151a` (`use_v12_fusion=False`, `v12_mode="none"`,
    `w_log_pos=0.31, w_log_neg=0.31, enable_tier2_unan=False, pos_r1_cap=120, neg_r1_cap=35`,
    `use_stage_d=False`) — saves 15-20m runtime and eliminates V12 DB-fusion drift!
  - Weapon 2 (`v154` Unleashed Dual-T4 De Novo, zlib+base64 embedded with SHA-256 verification):
      1. Within-Test-Cohort Percentile Gate (`p_pct in (0, 1]`) on our calibrated 5-Family Pure-NumPy
         Continuum Gate (`OOF AUROC 0.8705, Brier 0.1403, Blind Avg 0.7725, Top-15% R1-miss 97.2%`).
      2. Parallel Dual-T4 (`cuda:0 + cuda:1`) 5-Backbone Winning Roster (`E7, E12, E4` on `cuda:0`
         + `E1, P2_Stage3_Joint_GARL` on `cuda:1`), `batch_mols=10`, `max_mols_rerun=650`,
         `max_budget_s=3600.0` (hard-capped at `8.40h - elapsed - 420s = 8.28h` via `NB_T0`).
      3. Calibrated 7-Judge Consensus Court vs DB Rank-1 (`L[0]`, keeping 8-model `V12+RRKM` as
         Judges #6 & #7!) across top-6 novel isomers + `CC0-1.0` 1-step NP SMARTS Biotransforms +
         High-Confidence `@R1` Unlock (`p_pct >= 0.88`) + 2-Candidate Multi-Injection (`p_pct >= 0.62`,
         `@R1+@R3 / @R2+@R3 / @R3+@R4`).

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
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146D_DIR = SCR / "jh_push_v146d_san531_cf3arch_ms0"
V146D_NB = V146D_DIR / "casmi26-v146d-san531-cf3arch-ms0.ipynb"
V146D_META = V146D_DIR / "kernel-metadata.json"
DEFAULT_ROSTER_JSON = SCR / "v153_winning_roster.json"

V145_DS = "thomasjones98/casmi26-v145-all-assets"
V147_DS = "thomasjones98/casmi26-v147-a100-assets"
V150_UNI_DS = "thomasjones98/casmi26-v150-unified-assets"
V151_WISE_DS = "thomasjones98/casmi26-v151-wise-v12rrkm"
V152_STEP_DS = "thomasjones98/casmi26-v152-step-v12rrkm"
V153_UNI_DS = "thomasjones98/casmi26-v153-v12-and-denovo"
V12_RRKM_DS = "raykkretzschmar/casmi26-gen-v12-rrkm"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route2.build_v148a_conts1_gold import (
    patch_cell7_runner_readonly_export,
    patch_cell41_export_swaps_and_b8_neg,
)
from route2.build_v152_finale_ladder import (
    _code_cell,
    _pack_py_module,
    make_cell_v152_meta,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_backbone_roster(roster: list[dict] | None) -> list[dict] | None:
    if roster is None:
        return None
    cleaned: list[dict] = []
    for item in roster:
        clean_item: dict = {}
        for k, v in dict(item).items():
            if k == "ckpt_local":
                continue
            if isinstance(v, str) and (v.startswith("/Users/") or "/Users/" in v):
                continue
            clean_item[k] = v
        cleaned.append(clean_item)
    return cleaned


def make_cell_denovo_v154(
    tag_prefix: str,
    *,
    allow_r1: bool = True,
    r1_ppct_min: float = 0.88,
    min_select_ppct: float = 0.30,
    max_insert_per_mol: int = 2,
    multi_insert_ppct_min: float = 0.62,
    max_mols_rerun: int = 650,
    max_budget_s: float = 3600.0,
    batch_mols: int = 10,
    enable_v12_judge: bool = True,
    backbone_roster: list[dict] | None = None,
) -> str:
    sha_v154, zb64_v154 = _pack_py_module(ROOT / "route2/denovo_disagreement_court_v154.py")
    sha_lat = _sha256_file(ROOT / "lm/b8_latent_commitment.py")
    sha_d152 = _sha256_file(ROOT / "route2/denovo_disagreement_court_v152.py")
    sha_v12 = _sha256_file(ROOT / "route2/v152_gen_v12_rrkm_scorer.py")
    sha_gate = _sha256_bytes(ROOT / "route2/v153_continuum_5fam_gate.npz")
    clean_roster = _sanitize_backbone_roster(backbone_roster)
    expected_bb = len(clean_roster) if clean_roster else 5

    return f"""# ===== Weapon 2 (`{tag_prefix}`): Unleashed Dual-T4 Percentile-Gated 7-Judge De Novo + SMARTS Court (`v154`) =====
try:
    import base64 as _dn_b64, glob as _dn_glob, hashlib as _dn_h, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys, zlib as _dn_z
    from pathlib import Path as _dn_Path

    _dn_root = _dn_Path('/kaggle/working')
    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

    # 1. Unpack & SHA-256 verify embedded `denovo_disagreement_court_v154.py` + verified assets from mounted `casmi26-v153-v12-and-denovo`!
    _dn_v154_src = _dn_z.decompress(_dn_b64.b64decode({zb64_v154!r})).decode('utf-8')
    assert _dn_h.sha256(_dn_v154_src.encode('utf-8')).hexdigest() == {sha_v154!r}, 'SHA mismatch for embedded denovo_disagreement_court_v154.py!'
    (_dn_root / 'denovo_disagreement_court_v154.py').write_text(_dn_v154_src, encoding='utf-8')

    _dn_gate_hits = sorted(_dn_glob.glob('/kaggle/input/**/v153_continuum_5fam_gate.npz', recursive=True))
    assert _dn_gate_hits, 'Missing v153_continuum_5fam_gate.npz in mounted casmi26-v153-v12-and-denovo dataset!'
    _dn_v153_root = _dn_Path(_dn_gate_hits[0]).parent

    def _dn_install_verified(_fname, _sha, _dsts):
        _src_p = _dn_v153_root / _fname
        assert _src_p.is_file(), f'Missing {{_src_p}}!'
        _raw = _src_p.read_text(encoding='utf-8')
        assert _dn_h.sha256(_raw.encode('utf-8')).hexdigest() == _sha, f'SHA mismatch for {{_fname}}!'
        for _d in _dsts:
            _p = _dn_Path(_d)
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(_raw, encoding='utf-8')

    _dn_install_verified('b8_latent_commitment.py', {sha_lat!r}, ['/kaggle/working/lm/b8_latent_commitment.py', '/kaggle/working/b8_latent_commitment.py'])
    _dn_install_verified('denovo_disagreement_court_v152.py', {sha_d152!r}, ['/kaggle/working/denovo_disagreement_court_v152.py'])
    _dn_install_verified('v152_gen_v12_rrkm_scorer.py', {sha_v12!r}, ['/kaggle/working/v152_gen_v12_rrkm_scorer.py'])
    _dn_gate_src = _dn_v153_root / 'v153_continuum_5fam_gate.npz'
    assert _dn_gate_src.is_file() and _dn_h.sha256(_dn_gate_src.read_bytes()).hexdigest() == {sha_gate!r}, 'Missing/bad v153_continuum_5fam_gate.npz!'
    (_dn_root / 'v153_continuum_5fam_gate.npz').write_bytes(_dn_gate_src.read_bytes())

    _dn_sys.path[:] = ['/kaggle/working'] + [p for p in _dn_sys.path if p != '/kaggle/working']
    for _modk in ('lm.b8_latent_commitment', 'b8_latent_commitment', 'denovo_disagreement_court_v152', 'denovo_disagreement_court_v154', 'v152_gen_v12_rrkm_scorer'):
        _dn_sys.modules.pop(_modk, None)
    if 'lm' in _dn_sys.modules and hasattr(_dn_sys.modules['lm'], '__path__'):
        _dn_sys.modules['lm'].__path__[:] = ['/kaggle/working/lm'] + [p for p in _dn_sys.modules['lm'].__path__ if p != '/kaggle/working/lm']

    # 2. Locate all checkpoint & helper directories
    _dn_a100 = _dn_Path(str(globals().get('_V147_A100_DIR') or ''))
    if not (_dn_a100 / 'arm4_b8_garl_best_fp16.pt').is_file():
        _ha = sorted(_dn_glob.glob('/kaggle/input/**/arm4_b8_garl_best_fp16.pt', recursive=True))
        assert _ha, 'Missing A100 De Novo checkpoints!'
        _dn_a100 = _dn_Path(_ha[0]).parent
    if str(_dn_a100) not in _dn_sys.path:
        _dn_sys.path.insert(1, str(_dn_a100))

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

    _dn_v153_dirs = sorted({{str(_dn_v153_root)}} | {{
        str(_dn_Path(_p).parent)
        for _pat in ('/kaggle/input/**/*_winner_fp16.pt', '/kaggle/input/**/*v153*/*.pt')
        for _p in _dn_glob.glob(_pat, recursive=True)
        if not _dn_Path(_p).name.startswith('._')
    }})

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
    _dn_site_dir = globals().get('_V134_SITE_DIR') or globals().get('_V134_SITE') or '/kaggle/working/ice_site'

    import denovo_disagreement_court_v154 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v154(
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
        r1_ppct_min={float(r1_ppct_min)!r},
        min_select_ppct={float(min_select_ppct)!r},
        max_insert_per_mol={int(max_insert_per_mol)!r},
        multi_insert_ppct_min={float(multi_insert_ppct_min)!r},
        enable_regio_refine=True,
        enable_smarts_biotransform=True,
        weak_mids=_dn_weak,
        regioxl_scores=_dn_v12_all4,
        max_mols_rerun={int(max_mols_rerun)!r},
        max_mols_smoke=4,
        batch_mols={int(batch_mols)!r},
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
        enable_v12_judge={bool(enable_v12_judge)!r},
        ckpt_mode='8avg',
        enable_tier3_starved_fill=True,
        v12_dag_cache=globals().setdefault('_V151_DAG_CACHE', {{}}),
        v12_specs_cache=globals().setdefault('_V151_SPECS_CACHE', {{}}),
        v153_ckpt_dirs=_dn_v153_dirs,
        backbone_roster={clean_roster!r},
        gate_npz_path=str(_dn_root / 'v153_continuum_5fam_gate.npz'),
        protected_r1_mids=globals().get('_V152_STAGED_R1_MIDS'),
    )
    print('[AUDIT-{tag_prefix}-DENOVO154]', _dn_json.dumps(_dn_aud), flush=True)
    if not _dn_is_rr:
        assert _dn_aud.get('status') in ('dryrun_smoke_ok', 'applied', 'applied_zero_passed', 'applied_zero_novel'), f'DeNovo154 smoke fail: {{_dn_aud}}'
        assert _dn_aud.get('continuum_gate_model') == '5fam_LR1_Elast_SVCRBF_RFd4_MLPBag5', f'5-fam gate not active: {{_dn_aud}}'
        assert _dn_aud.get('p_pct_active') is True, f'p_pct gate not active: {{_dn_aud}}'
        assert _dn_aud.get('selected_mols', 0) >= 1, f'DeNovo154 selected_mols=0: {{_dn_aud}}'
        assert len(_dn_aud.get('backbones_used') or []) == {int(expected_bb)}, f'DeNovo154 expected {int(expected_bb)} backbones: {{_dn_aud}}'
        assert _dn_aud.get('site_dir_ok'), f'site_dir_ok false on smoke: {{_dn_aud}}'
        assert _dn_aud.get('side1_median_dr_fw_k1') is not None and _dn_aud.get('side1_median_dr_fw_k3') is not None, f'Side-1 continuum dr_vs_fw null: {{_dn_aud}}'
        assert (_dn_aud.get('p_pct_summary') or {{}}).get('n_elig', 0) >= 1, f'p_pct_summary empty: {{_dn_aud}}'
        if _dn_aud.get('shortlisted_pos', 0) >= 1:
            assert _dn_aud.get('gl_scored', 0) >= 1 and _dn_aud.get('ice_scored', 0) >= 1, f'GL/ICE Supreme Court did not execute on POS smoke: {{_dn_aud}}'
        if {bool(enable_v12_judge)!r} and (_dn_aud.get('shortlisted_pos', 0) + _dn_aud.get('shortlisted_neg', 0)) >= 1:
            assert not _dn_aud.get('v12_judge_err'), f'V12+RRKM Stage-3C judge errored on smoke: {{_dn_aud}}'
            assert _dn_aud.get('v12_judge_scored', 0) >= 1, f'V12+RRKM Stage-3C judge scored 0 on smoke: {{_dn_aud}}'
            assert _dn_aud.get('v12_judge_n_models', 0) == 8, f'V12+RRKM Stage-3C expected 8 models on smoke: {{_dn_aud}}'
except Exception as _dn_e:
    import os as _dn_oe, traceback as _dn_tb
    _dn_tb.print_exc()
    print('[AUDIT-{tag_prefix}-DENOVO154] fallback unchanged:', repr(_dn_e)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def build_v154_for_account(
    base_nb: dict,
    base_meta: dict,
    cell7_patched: str,
    *,
    account: str,
    unified_ds: str,
    v153_ds: str,
    meta_cfg: dict,
    denovo_kw: dict,
) -> tuple[Path, float]:
    slug = "casmi26-v154-v151a-unleashed-dn-ms0"
    title = "CASMI26 v154 v151a Unleashed DualT4 DN ms0"
    tag_prefix = "V154"

    nb = copy.deepcopy(base_nb)
    nb.get("metadata", {}).pop("kaggle", None)

    c0_old = "".join(nb["cells"][0]["source"])
    summary_md = (
        "> **Final-Slot `#5` (`v154` Unleashed Dual-T4 De Novo on Proven `#1` `v151a` Bedrock)**: "
        "Exact proven `#1` Top-2 hidden-decimal `v151a` bedrock (`use_v12_fusion=False`, `v12_mode=\"none\"`, "
        "`w_log_pos=0.31`, `w_log_neg=0.31`, `enable_tier2_unan=False`, `pos_r1_cap=120`, `neg_r1_cap=35`, "
        "zero V12 DB-fusion drift & +15-20m runtime headroom!) + "
        "Within-Test-Cohort Percentile Gate (`p_pct in (0, 1]` on our 5-Family Pure-NumPy Continuum Gate: "
        "`OOF AUROC 0.8705`, `Brier 0.1403`, `Blind Transfer Avg 0.7725 [ZL-timsTOF 0.7745, DM-200 0.7705]`, `Top-15% R1-miss 97.2%`) + "
        "Parallel Dual-T4 (`cuda:0 + cuda:1`) 5-Backbone Winning Roster (`650` mols, `batch_mols=10`, `3600s` budget hard-capped at `8.28h`) + "
        "1-Step NP SMARTS Biotransform + Calibrated 7-Judge Rank-1 Consensus Court (keeping 8-model `V12+RRKM` as Judges `#6 & #7`, "
        "`@R1` unlock `p_pct >= 0.88`, 2-cand multi-injection `p_pct >= 0.62`, `@R2–@R5` & Tier-3 tail fill!)."
    )
    extra_credits = (
        "\n- **raykkretzschmar** (`raykkretzschmar/casmi26-gen-v12-rrkm`, `CC0-1.0`): Pure generative combinatorial "
        "fragmentation DAG forward physics (`GenFwdDAG-V12` `v12/v12b/v12c`, `comb_frag_tree`, `comb_frag_gnn_kit`) "
        "and physics-informed statistical rate kinetics (`NeuralRRKM-V1`), built on `jnliang`'s `CC0-1.0` `v6_phys_kit` / `v10_fwdfrag_kit`."
        "\n- **zjzdgrzh** (`zjzdgrzh/casmi26-physbreak-isomer-v1`, `CC0-1.0`): 1-step natural-product metabolic SMARTS "
        "biotransformation reactions (`smarts_biotransform.py`: `±CH2, ±O, ±H2, ±Ac <= 4.5 ppm`), inspired by Japan OpenData Lab, haideptry, and Mahou Lettuce."
    )
    nb["cells"][0]["source"] = f"# {title}\n\n{summary_md}{extra_credits}\n\n---\n\n{c0_old}".splitlines(keepends=True)
    nb["cells"][7]["source"] = cell7_patched.splitlines(keepends=True)

    c41_orig = "".join(nb["cells"][41]["source"])
    nb["cells"][41]["source"] = patch_cell41_export_swaps_and_b8_neg(c41_orig).splitlines(keepends=True)

    c_proof = copy.deepcopy(nb["cells"][44])
    extra = [
        _code_cell(make_cell_v152_meta(tag_prefix, meta_cfg)),
        _code_cell(make_cell_denovo_v154(tag_prefix, **denovo_kw)),
        c_proof,
    ]
    nb["cells"] = nb["cells"][:42] + extra

    # Mandatory AST + Compliance Verification
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"{slug}:cell_{idx}")
        else:
            c.pop("outputs", None)
            c.pop("execution_count", None)

    c7_src = "".join(nb["cells"][7]["source"])
    tree7 = ast.parse(c7_src)
    b85_7 = next(
        ast.literal_eval(n.args[0])
        for n in ast.walk(tree7)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
    )
    raw7 = lzma.decompress(base64.b85decode(b85_7)).decode("utf-8")
    assert "d1e757c2b71b46e6" in raw7, f"FROZEN_SHA256 missing in decompressed Cell 7 of {slug}!"
    c_dn_src = "".join(nb["cells"][-2]["source"])
    assert "ckpt_local" not in c_dn_src and "/Users/" not in c_dn_src, f"Local macOS path leaked into De Novo cell of {slug}!"
    c_last_src = "".join(nb["cells"][-1]["source"])
    assert "000-v66ag-proof.json" in c_last_src, f"Proof cell is not strictly last in {slug}!"

    c18_src = "".join(nb["cells"][18]["source"])
    tree18 = ast.parse(c18_src)
    b85_18 = next(
        ast.literal_eval(n.args[0])
        for n in ast.walk(tree18)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b85decode"
    )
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
    nb_out.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    kb = nb_out.stat().st_size / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.2f} KB >= 1024 KB!"

    ds = [
        d for d in base_meta["dataset_sources"]
        if d not in (V145_DS, V147_DS, V150_UNI_DS, V151_WISE_DS, V152_STEP_DS, V153_UNI_DS, V12_RRKM_DS)
    ]
    ds.append(unified_ds)
    ds.append(v153_ds)
    assert len(ds) == len(set(ds)), f"Duplicate dataset_sources in {slug}!"
    ks = list(base_meta.get("kernel_sources") or [])
    ms = list(base_meta.get("model_sources") or [])
    assert len(ds) == 24 and len(ks) == 1 and len(ms) == 0 and (len(ds) + len(ks) + len(ms)) == 25, (
        slug, len(ds), len(ks), len(ms)
    )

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
    print(
        f"[build_v154] PASS {account}/{slug} | {kb:.2f} KB | cells={len(nb['cells'])} | "
        f"ds={len(ds)} ks={len(ks)} ms={len(ms)} tot={len(ds)+len(ks)+len(ms)} -> {out_dir}"
    )
    return out_dir, kb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets_ds", default=V150_UNI_DS)
    ap.add_argument("--v153_ds", default=V153_UNI_DS)
    ap.add_argument("--roster_json", default=str(DEFAULT_ROSTER_JSON))
    ap.add_argument("--accounts", nargs="+", default=["thomasjones98", "johnnyhyland"])
    args = ap.parse_args()

    roster_p = Path(args.roster_json)
    assert roster_p.is_file(), f"Missing winning roster JSON: {roster_p}"
    roster = _sanitize_backbone_roster(json.loads(roster_p.read_text(encoding="utf-8")))
    assert roster and len(roster) == 5, f"Expected 5 winning backbones in {roster_p}, got {len(roster or [])}"

    base_nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    base_meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    cell7_patched = patch_cell7_runner_readonly_export("".join(base_nb["cells"][7]["source"]))

    cfg_v151a = dict(
        stage_b_first=True,
        use_dualpol_fwn=True,
        use_parallax_shield=True,
        w_log_pos=0.31,
        w_log_neg=0.31,
        lib_guard=0.80,
        enable_open_r1=True,
        w_fw_pos_t1=0.42,
        w_fw_neg_t1=0.65,
        fg_t1=0.70,
        ag_t1=0.75,
        enable_tier2_unan=False,
        enable_extreme_shield_unlock=False,
        net_min=0.05,
        pos_r1_cap=120,
        neg_r1_cap=35,
        enable_cf_rescue=True,
        cf_cap=20,
        v12_mode="none",
    )

    denovo_kw = dict(
        allow_r1=True,
        r1_ppct_min=0.88,
        min_select_ppct=0.30,
        max_insert_per_mol=2,
        multi_insert_ppct_min=0.62,
        max_mols_rerun=650,
        max_budget_s=3600.0,
        batch_mols=10,
        enable_v12_judge=True,
        backbone_roster=roster,
    )

    for acct in args.accounts:
        build_v154_for_account(
            base_nb,
            base_meta,
            cell7_patched,
            account=acct,
            unified_ds=args.assets_ds,
            v153_ds=args.v153_ds,
            meta_cfg=cfg_v151a,
            denovo_kw=denovo_kw,
        )


if __name__ == "__main__":
    main()
