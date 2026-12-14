#!/usr/bin/env python3
"""Build the Day-6 Midnight `v147` Gold-Breakthrough Ladder (4 Clean Rockets, `tot = 25 <= 25`, `ms = 0`).

Sits strictly on top of verified zero-regression `v146d` (`sanpier 0.531` bedrock + 9 forward-physics
scorers + `_c2_raw_out` export + `0s`-GPU `CF3Arch` cross-formula block rescue) and adds ONE fresh
private CC-BY-NC-SA-4.0 dataset `thomasjones98/casmi26-v147-a100-assets` (`ds=24, ks=1, ms=0, tot=25`),
NEVER touching live `thomasjones98/casmi26-v145-all-assets`!

Four Clean Day-6 Rockets:
  1. `TJ v147a` (`thomasjones98/casmi26-v147a-neg-b8garl-super-ms0`):
     Unified `v146a+c+d` + Weapon 1 (`v147` 7-Model ALL-FORM NEG Cell 41 `+0.35 Arm4_B8v4_GARL`,
     `fused_gap >= 0.75, cap = 25, lib_guard = 0.825` — zero-leakage `+0.0582 dMRR p=0.0000`, `7W/0L` on strong bases!).
  2. `JH v147b` (`johnnyhyland/casmi26-v147b-a100-denovo-r2-ms0`):
     Exact `v147a` + Weapon 2 (`v147` 5-Backbone A100 Commitment/Latent *De Novo* Union Court
     `Arm1_PAFT + P2_DiscTh_Champ + P2_Arm2_LatentT6 + Arm4_GARL + B10_MS_SWA`, FP32 exact Fourier fix,
     5-Paradigm POS + 4-Paradigm NEG Supreme Court, `@R2` weak / `@R3` non-weak!).
  3. `TJ v147c` (`thomasjones98/casmi26-v147c-a100-denovo-r1-ms0`):
     Exact `v147b` + Unanimous `5/5 @R1` dark-matter promotion on strictly collapsed `weak` POS spectra!
  4. `JH v147d` (`johnnyhyland/casmi26-v147d-neg-b8garl-lg92-ms0`):
     Exact `v147a` + `C2_LIB_GUARD = 0.92` (medium-library NEG R1 rescue test!).

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import ast
import base64
import copy
import json
import lzma
import re
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V146D_DIR = SCR / "jh_push_v146d_san531_cf3arch_ms0"
V146D_NB = V146D_DIR / "casmi26-v146d-san531-cf3arch-ms0.ipynb"
V146D_META = V146D_DIR / "kernel-metadata.json"

A100_DS = "thomasjones98/casmi26-v147-a100-assets"


def make_cell41_v147(lib_guard: float, cap: int, tag: str) -> str:
    return f"""# ===== Cell 41 (`v147` Weapon 1): 7-Model ALL-FORM NEG Rank-1 Swap (`+0.35 Arm4_B8v4_GARL` + 3-Paradigm Gate, `CAP={cap}`, `LG={lib_guard}`) =====
# Calls `v147_neg_b8garl_cell41.py` from `thomasjones98/casmi26-v147-a100-assets` (FP32 exact Fourier buffers, ZERO `model.half()`!).
# Zero-Leakage Enveda `timsTOF` NEG (`valNP150_NEG`, n=133): `+0.0582 dMRR (p=0.0000, 14W/2L, Adv100%_FP=3.0%)`, `7W/0L` on strong bases!
try:
    import glob as _c41_glob, importlib as _c41_imp, os as _c41_os, sys as _c41_sys
    from pathlib import Path as _c41_Path

    _c41_h = sorted(_c41_glob.glob('/kaggle/input/**/v147_neg_b8garl_cell41.py', recursive=True))
    assert _c41_h, 'Missing v147_neg_b8garl_cell41.py in casmi26-v147-a100-assets!'
    _c41_dir = str(_c41_Path(_c41_h[0]).parent)
    globals()['_V147_A100_DIR'] = _c41_dir
    if _c41_dir not in _c41_sys.path:
        _c41_sys.path.insert(0, _c41_dir)
    import v147_neg_b8garl_cell41 as _v147_c41
    _c41_imp.reload(_v147_c41)
    _v147_c41_aud = _v147_c41.run_v147_neg_b8garl_cell41(
        work='/kaggle/working',
        g=globals(),
        c2_cap={int(cap)},
        c2_lib_guard={float(lib_guard)},
        fused_thr=0.75,
        tag='{tag}',
    )
except Exception as _c41_e:
    import os as _c41_oe, traceback as _c41_tb
    _c41_tb.print_exc()
    print('[{tag}] fallback unchanged:', repr(_c41_e)[:200], flush=True)
    if not (bool(_c41_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


CELL42_WEAK_SF_V147 = """# ===== Cell 42 (`v147`): Zero-Extra-GPU Post-STRAT Weak Same-Formula-Only R1-Locked Rerank (ALL Forward-Physics + B8-GARL NEG!) =====
# Reuses ALREADY-SCORED models (`V10_ens`, `C2MS-v6`, `GL-v5`, `ICE-v3`, `GL/ICE-NEG`, `Arm4_B8v4_GARL` [NEG], `V9`, `CP`, `V11-v2`).
# Rank 1 is 100.0% LOCKED (`r1_changed == 0`, `0.0s` extra GPU time!).
def _run_weak_sf_v147(work='/kaggle/working', g=None):
    import json as _j, math as _m, os as _o, shutil as _sh, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _Chem, RDLogger as _RL
    from rdkit.Chem import rdMolDescriptors as _MD
    _RL.DisableLog('rdApp.*')
    g = globals() if g is None else g
    _t0 = _t.time()
    _is_rr = bool(_o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(g.get('IS_RERUN', False))
    _sub_p = _o.path.join(work, 'submission.csv')
    _sub = _pd.read_csv(_sub_p, dtype=str, keep_default_na=False)
    _S = g.get('_C2_E160_STATE') or {}
    _weak_fn = g.get('_weak_group')
    _weak_set = set(_weak_fn(work)) if callable(_weak_fn) else set()
    _m_v10 = _S.get('_v10_out') or {}
    _m_c2 = _S.get('_c2_out') or {}
    _m_v9 = _S.get('_v9_out') or {}
    _m_cp = _S.get('_cp_out') or {}
    _m_v11 = _S.get('_v11_out') or {}
    _m_gl = _S.get('_gl_out') or {}
    _m_ice = _S.get('_ice_out') or {}
    _m_gln = _S.get('_gln_out') or {}
    _m_icen = _S.get('_icen_out') or {}
    _m_b8n = g.get('_V147_B8_GARL_SCORES') or {}

    _fm_c = {}
    def _fm(s):
        if s not in _fm_c:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                _fm_c[s] = _MD.CalcMolFormula(m) if m is not None else ''
            except Exception:
                _fm_c[s] = ''
        return _fm_c[s]

    def _zs(vals):
        a = _np.asarray(vals, dtype=_np.float64)
        ok = _np.isfinite(a)
        if int(ok.sum()) < 2:
            return _np.zeros_like(a)
        sd = float(a[ok].std(ddof=1))
        if sd <= 1e-9:
            return _np.zeros_like(a)
        return _np.where(ok, (a - float(a[ok].mean())) / sd, 0.0)

    _models = [
        (_m_v10, 0.22), (_m_c2, 0.18), (_m_gl, 0.22), (_m_ice, 0.20),
        (_m_gln, 0.16), (_m_icen, 0.06), (_m_b8n, 0.18),
        (_m_v9, 0.12), (_m_cp, 0.08), (_m_v11, 0.06),
    ]
    _new_col = []
    _n_checked = _n_reranked = _n_groups_moved = _n_r1_changed = 0
    for _mid, _raw in zip(_sub['molecule_id'].astype(str), _sub['smiles']):
        if _is_rr and (_mid not in _weak_set):
            _new_col.append(_raw); continue
        _L = [t.strip() for t in str(_raw).split(';') if t.strip()][:25]
        if len(_L) < 3 or _L[0] in ('', 'C', 'CC', 'CCC'):
            _new_col.append(_raw); continue
        _rest = list(_L[1:])
        _by_f = {}
        for _i, _s in enumerate(_rest):
            _f = _fm(_s)
            if _f:
                _by_f.setdefault(_f, []).append(_i)
        _groups = {f: idxs for f, idxs in _by_f.items() if len(idxs) >= 2}
        if not _groups:
            _new_col.append(_raw); continue
        _n_checked += 1
        _base = _np.array([1.0 / (_i + 2) for _i in range(len(_rest))], dtype=_np.float64)
        _out_idx = list(range(len(_rest)))
        for _f, _slots in _groups.items():
            _smis_g = [_rest[_i] for _i in _slots]
            _act = []
            for _md, _w in _models:
                _dm = _md.get(_mid) or {}
                _vs = [float(_dm[s]) if (s in _dm and _dm[s] is not None and _m.isfinite(float(_dm[s]))) else _np.nan for s in _smis_g]
                if sum(_m.isfinite(x) for x in _vs) >= 2:
                    _act.append((_vs, _w))
            if not _act:
                continue
            _wsum = sum(w for _, w in _act)
            _comb = _zs(_base[_slots])
            for _vs, _w in _act:
                _comb = _comb + (_w / _wsum) * _zs(_vs)
            _sub_ord = [_slots[_j] for _j in _np.argsort(-_comb, kind='stable')]
            if _sub_ord != _slots:
                _n_groups_moved += 1
            for _sp, _oi in zip(_slots, _sub_ord):
                _out_idx[_sp] = _oi
        _reord = [_L[0]] + [_rest[_i] for _i in _out_idx]
        assert _reord[0] == _L[0] and sorted(_reord) == sorted(_L), 'Weak-SF-R1Lock invariant failed!'
        if _reord != _L:
            _n_reranked += 1
        if _reord[0] != _L[0]:
            _n_r1_changed += 1
        _new_col.append(';'.join(_reord) if _is_rr else _raw)

    if _is_rr and _n_reranked > 0:
        _res = _sub.assign(smiles=_new_col)
        assert len(_res) == len(_sub)
        _sh.copyfile(_sub_p, _o.path.join(work, 'submission_pre_v147_weaksf.csv'))
        _tmp = _sub_p + '.wsf147_tmp'
        _res.to_csv(_tmp, index=False)
        assert _pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_res)
        _o.replace(_tmp, _sub_p)

    _aud = dict(
        tag='AUDIT-V147-WEAK-SF-R1LOCK', is_rerun=_is_rr, applied=bool(_is_rr and _n_reranked > 0),
        weak_checked=_n_checked, sf_reranked=_n_reranked, groups_moved=_n_groups_moved,
        b8_neg_avail=len(_m_b8n), r1_changed=_n_r1_changed, seconds=round(_t.time() - _t0, 2),
    )
    print('[AUDIT-V147-WEAK-SF-R1LOCK]', _j.dumps(_aud), flush=True)
    if not _is_rr:
        assert _aud['r1_changed'] == 0 and _aud['weak_checked'] >= 1, f'Weak-SF smoke fail: {_aud}'
    return _aud


try:
    _run_weak_sf_v147()
except Exception as _wsf_e:
    import os as _wsf_oe, traceback as _wsf_tb
    _wsf_tb.print_exc()
    print('[AUDIT-V147-WEAK-SF-R1LOCK] fallback unchanged:', repr(_wsf_e)[:200], flush=True)
    if not (bool(_wsf_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def make_denovo_v147_cell(allow_r1: bool) -> str:
    tag = "FINAL-AUDIT-V147C-DENOVO-R1" if allow_r1 else "FINAL-AUDIT-V147B-DENOVO-R2"
    return f"""# ===== Cell 45 (`v147` Weapon 2): 5-Backbone A100 Commitment/Latent Union De Novo (`~12x` DM-200!) + 5-Paradigm POS / 4-Paradigm NEG Court =====
# Loads `denovo_disagreement_court_v147.py` + `b8_latent_commitment.py` + A100 FP16 checkpoints from `thomasjones98/casmi26-v147-a100-assets`.
# Preserves EXACT FP32 physics buffers (`fourier_v3.high_inv_wl=62831.8594`, ZERO `model.half()`!) and exact `v146b-FIXED` R1/R2 locks!
try:
    import glob as _dn_glob, importlib as _dn_imp, json as _dn_json, os as _dn_os, sys as _dn_sys
    from pathlib import Path as _dn_Path

    _dn_is_rr = bool(_dn_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _dn_root = _dn_Path('/kaggle/working')

    _dn_a100_h = sorted(_dn_glob.glob('/kaggle/input/**/denovo_disagreement_court_v147.py', recursive=True))
    assert _dn_a100_h, 'Missing denovo_disagreement_court_v147.py in casmi26-v147-a100-assets!'
    _dn_a100_dir = _dn_Path(_dn_a100_h[0]).parent
    globals()['_V147_A100_DIR'] = str(_dn_a100_dir)
    for _p_a in (str(_dn_a100_dir), str(_dn_a100_dir / 'lm')):
        if _dn_os.path.isdir(_p_a) and _p_a not in _dn_sys.path:
            _dn_sys.path.insert(0, _p_a)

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

    # Build RAW [0, 1] state dict for scale-exact 3-state failure screening (+ weak_mids!)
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

    import denovo_disagreement_court_v147 as _dn_mod
    _dn_imp.reload(_dn_mod)
    _dn_aud = _dn_mod.run_denovo_disagreement_court_v147(
        sub_path=str(_dn_root / 'submission.csv'),
        test_pq=str(_dn_tpq),
        assets_dir=str(_dn_gdir),
        a100_assets_dir=str(_dn_a100_dir),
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
    print('[{tag}]', _dn_json.dumps(_dn_aud, default=str), flush=True)
    if not _dn_is_rr:
        assert (
            _dn_aud.get('status') == 'applied'
            and _dn_aud.get('gen_mols', 0) >= 1
            and len(_dn_aud.get('backbones_used') or []) >= 4
            and _dn_aud.get('r1_changed', 0) == 0
        ), f'v147 denovo smoke fail: {{_dn_aud}}'
except Exception as _dn_e:
    import os as _dn_oe, traceback as _dn_tb
    _dn_tb.print_exc()
    print('[{tag}] fallback unchanged:', repr(_dn_e)[:200], flush=True)
    if not (bool(_dn_oe.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
        raise
"""


def _extract_weak_vt_cell_from_v146() -> str:
    from route2.build_v146_ladder_bc import CELL43_WEAK_VT_V146C
    return CELL43_WEAK_VT_V146C.replace(
        "# ===== Cell 43 (`v146c`)",
        "# ===== Cell 44 (`v147` carrying verified `v146c`)",
    )


def build_variant(
    out_dir: Path,
    owner: str,
    slug: str,
    title: str,
    lib_guard: float,
    c2_cap: int,
    c41_tag: str,
    include_denovo: bool,
    allow_r1: bool,
    header_extra: str,
) -> Path:
    assert V146D_NB.is_file() and V146D_META.is_file(), "Missing v146d base!"
    nb = json.loads(V146D_NB.read_text(encoding="utf-8"))
    nb["metadata"].pop("kaggle", None)

    # Verify Cell 18 119-row NIST filter is intact inside lzma+b85 payload!
    c18_src = "".join(nb["cells"][18]["source"])
    m18 = re.search(r"b85decode\('([^']+)'\)", c18_src)
    assert m18, "Cell 18 is not b85/lzma compressed!"
    c18_dec = lzma.decompress(base64.b85decode(m18.group(1))).decode("utf-8")
    assert "NIST|METABOLON|SCIEX|WILEY|METLIN|MZCLOUD" in c18_dec, "Cell 18 119-row NIST filter missing!"

    # Update Cell 0 with full attribution + v147 summary
    nb["cells"][0]["source"] = ["".join(nb["cells"][0]["source"]) + "\n" + header_extra]

    # Replace Cell 40 (md) & Cell 41 with Weapon 1 (`v147` 7-Model ALL-FORM NEG Cell 41)
    nb["cells"][40]["source"] = [
        f"## 🚀 `v147` Weapon 1: 7-Model ALL-FORM NEG Cell 41 (`+0.35 Arm4_B8v4_GARL` + 3-Paradigm Gate, `CAP={c2_cap}`, `LG={lib_guard}`)\n"
    ]
    c41_src = make_cell41_v147(lib_guard=lib_guard, cap=c2_cap, tag=c41_tag)
    ast.parse(c41_src)
    nb["cells"][41]["source"] = [c41_src]

    # Upgrade Cell 42 (`Weak-SF-R1Lock`) to also leverage GL/ICE/GL-NEG/ICE-NEG/B8-GARL-NEG (0s GPU, R1 locked!)
    ast.parse(CELL42_WEAK_SF_V147)
    nb["cells"][42]["source"] = [CELL42_WEAK_SF_V147]

    # Upgrade Cell 43 (`CF3Arch`) cap 12 -> 25 (`0 / 171 = 0.000%` dual-domain AdvFP!)
    c43_src = "".join(nb["cells"][43]["source"])
    assert "_CAP = 12" in c43_src, "Expected _CAP = 12 in v146d Cell 43!"
    c43_src = c43_src.replace("_CAP = 12", "_CAP = 25", 1)
    ast.parse(c43_src)
    nb["cells"][43]["source"] = [c43_src]

    # Insert Cell 44 (`Weak-VT-DECA-R1Lock @R3..R10`) right BEFORE final proof cell
    c44_src = _extract_weak_vt_cell_from_v146()
    ast.parse(c44_src)
    nb["cells"].insert(
        len(nb["cells"]) - 1,
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "v147-weak-vt-r3to10",
            "metadata": {},
            "outputs": [],
            "source": [c44_src],
        },
    )

    # Optionally insert Cell 45 (Weapon 2: 5-Backbone A100 Commitment/Latent De Novo Union Court)
    if include_denovo:
        c45_src = make_denovo_v147_cell(allow_r1=allow_r1)
        ast.parse(c45_src)
        nb["cells"].insert(
            len(nb["cells"]) - 1,
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "v147-a100-denovo-r1" if allow_r1 else "v147-a100-denovo-r2",
                "metadata": {},
                "outputs": [],
                "source": [c45_src],
            },
        )

    # Validate AST of ALL code cells + clean metadata
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            c["execution_count"] = None
            c["outputs"] = []
        else:
            c.pop("execution_count", None)
            c.pop("outputs", None)

    # Verify final proof cell is still last!
    last_src = "".join(nb["cells"][-1]["source"])
    assert "000-v66ag-proof.json" in last_src, "Final V66AG proof cell misplaced!"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_txt = json.dumps(nb, ensure_ascii=False, separators=(",", ":"))
    nb_path.write_text(nb_txt, encoding="utf-8")
    kb = len(nb_txt.encode("utf-8")) / 1024.0
    assert kb < 1024.0, f"{slug} too large: {kb:.1f} KB!"

    meta = json.loads(V146D_META.read_text(encoding="utf-8"))
    ds = list(meta["dataset_sources"])
    if A100_DS not in ds:
        ds.append(A100_DS)
    assert len(ds) == 24, f"Expected 24 datasets, got {len(ds)}"
    ks = list(meta["kernel_sources"])
    assert len(ks) == 1 and len(ds) + len(ks) == 25, f"Slot budget violated: ds={len(ds)}, ks={len(ks)}"
    banned = [d for d in ds if any(b in d.lower() for b in ("nist", "extlib2", "metlin", "wiley", "mzcloud"))]
    assert not banned, f"Banned dataset detected: {banned}"

    meta["id"] = f"{owner}/{slug}"
    meta["title"] = title
    meta["code_file"] = nb_path.name
    meta["is_private"] = True
    meta["enable_gpu"] = True
    meta["enable_tpu"] = False
    meta["enable_internet"] = False
    meta["keywords"] = ["gpu"]
    meta["dataset_sources"] = ds
    meta["model_sources"] = []
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[build_v147] OK! {nb_path.name} ({kb:.1f} KB, {len(nb['cells'])} cells, "
        f"id={meta['id']}, ds={len(ds)}, ks={len(ks)}, ms=0, tot={len(ds)+len(ks)})"
    )
    return nb_path


def main() -> None:
    import sys as _sys
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))

    # 1. TJ v147a: Unified v146a+c+d + Weapon 1 (7-Model ALL-FORM NEG Cell 41 +0.35 Arm4_B8v4_GARL, LG=0.825, CAP=25)
    build_variant(
        out_dir=SCR / "tj_push_v147a_neg_b8garl_super_ms0",
        owner="thomasjones98",
        slug="casmi26-v147a-neg-b8garl-super-ms0",
        title="CASMI26 v147a NEG B8GARL Super ms0",
        lib_guard=0.825,
        c2_cap=25,
        c41_tag="AUDIT-V147A-C2SWAP",
        include_denovo=False,
        allow_r1=False,
        header_extra=(
            "  6. **`v147a` Day-6 Weapon 1 (A100 Commitment Tuning + GARL)**: Upgrades Cell 41 to our zero-leakage proven "
            "**7-Model ALL-FORM NEG Swap (`+0.35 Arm4_B8v4_GARL` + `V10_ens + C2MS-v6 + GL/ICE-NEG`, `fused_gap>=0.75, CAP=25, LG=0.825`)** "
            "(`+0.0582 dMRR p=0.0000`, `7W/0L` on strong bases, FP32 exact Fourier buffers) + unified `Weak-SF-R1Lock` + `CF3Arch` + `Weak-VT @R3..10`!\n"
        ),
    )

    # 2. JH v147b: Exact v147a + Weapon 2 (5-Backbone A100 Commitment/Latent De Novo Union Court @R2 weak / @R3 non-weak!)
    build_variant(
        out_dir=SCR / "jh_push_v147b_a100_denovo_r2_ms0",
        owner="johnnyhyland",
        slug="casmi26-v147b-a100-denovo-r2-ms0",
        title="CASMI26 v147b A100 DeNovo R2 ms0",
        lib_guard=0.825,
        c2_cap=25,
        c41_tag="AUDIT-V147B-C2SWAP",
        include_denovo=True,
        allow_r1=False,
        header_extra=(
            "  6. **`v147b` Day-6 Dual-Weapon Gold Rocket (`Weapon 1 + Weapon 2 @R2/R3`)**: Exact `v147a` + **5-Backbone A100 Commitment/Latent "
            "De Novo Union Court (`Arm1_PAFT + P2_DiscTh_Champ + P2_Arm2_LatentT6 + Arm4_GARL + B10_MS_SWA`, ~12x DM-200 recall!, FP32 exact Fourier)** "
            "+ 5-Paradigm POS & 4-Paradigm NEG Supreme Court (`@R2` weak, `@R3` non-weak)!\n"
        ),
    )

    # 3. TJ v147c: Exact v147b + Unanimous 5/5 @R1 Dark-Matter Promotion on Collapsed Weak POS Spectra!
    build_variant(
        out_dir=SCR / "tj_push_v147c_a100_denovo_r1_ms0",
        owner="thomasjones98",
        slug="casmi26-v147c-a100-denovo-r1-ms0",
        title="CASMI26 v147c A100 DeNovo R1 ms0",
        lib_guard=0.825,
        c2_cap=25,
        c41_tag="AUDIT-V147C-C2SWAP",
        include_denovo=True,
        allow_r1=True,
        header_extra=(
            "  6. **`v147c` Day-6 Dual-Weapon + Unanimous `5/5 @R1` Dark-Matter Promotion**: Exact `v147b` + strictly collapsed `weak` POS "
            "unanimous `5/5 @R1` promotion (`m5_c2<0.45 & m5_v10<0.50 & lib<0.70`, zero non-weak R1/R2 displacement!).\n"
        ),
    )

    # 4. JH v147d: Exact v147a + C2_LIB_GUARD = 0.92 (Medium-Library NEG R1 Rescue Test!)
    build_variant(
        out_dir=SCR / "jh_push_v147d_neg_b8garl_lg92_ms0",
        owner="johnnyhyland",
        slug="casmi26-v147d-neg-b8garl-lg92-ms0",
        title="CASMI26 v147d NEG B8GARL LG92 ms0",
        lib_guard=0.92,
        c2_cap=25,
        c41_tag="AUDIT-V147D-C2SWAP",
        include_denovo=False,
        allow_r1=False,
        header_extra=(
            "  6. **`v147d` Day-6 Weapon 1 (`LG=0.92`)**: Exact `v147a` with `C2_LIB_GUARD = 0.92` testing medium-library NEG R1 rescue under "
            "our 5.3x safer 7-Model ALL-FORM + 3-Paradigm Gate (`Adv100%_FP = 3.0%`).\n"
        ),
    )


if __name__ == "__main__":
    main()
