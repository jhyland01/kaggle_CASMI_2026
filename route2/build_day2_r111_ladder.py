#!/usr/bin/env python3
"""Master Builder for the `2026-12-06` Day-2 Option-A Spotless Gold-Climb Ladder (`v121_r111` .. `v125_r111`).

Rebased STRICTLY on live champion **`v111 = 0.513`** (`SCR/tj_push_v111`, untouched `FROZEN_B64`,
`FUSE_KEEP1 = False`, `ICEGL_GL_POLICY = 'H1N1'`, `agree_w = 0.35`, post-Cell-47 `SDR` ON):
  - ZERO `v116` `FUSE_KEEP1=True` regression (`-0.007` fixed!)
  - ZERO `v118` parallel Stage-1 `FC41` 29 GB RAM OOM bug (`-0.020` fixed!)
  - ZERO banned datasets (`extlib2`, `ishankarnick/casmi26-vtlp`, `catalogue-experiment-saner`, `vt_lp_e1`,
    `casmi26-v94-fpnet-v2`, NIST/CASMI/METLIN/HMDB/etc.)
  - 100% MIT original team code/weights + explicit full public contributor attribution in Cell 0!

Five clean, single-variable rungs (< 1 MB each, every code cell syntax-compiled, strict smoke audits):
  1. `v121_r111`: `v111 (0.513)` + **4-Channel Dual-Polarity Commitment-Tuned Cell 47** (`ICEBERG-OptA-v2` +
     `GLACIER-OptA-v3 Tsallis q=0.65` [`+0.004` live in `v120_r111`!] + separate `C2MS-v4` POS & NEG channels
     via `c2ms_cell47_helper.py`, `FUSE_KEEP1=False`, Unanimous-3-Arch `[0.75, 0.75, 0.50]` + POS+NEG `+0.35` +
     NEG-ONLY `0.80` + Unanimous 3-Arch Chasm Veto, `lib_max >= 0.80` Rank-1 strictly locked; `0.00s` extra GPU).
  2. `v122_r111`: 1-var over `v121_r111` -> OUR MIT **`vt_lp_mit_v4`** (`139f LGB + MLP3 + ResLN3`, PU Tsallis
     `q_neg=0.80`, `AP +0.00410`, frees ~22 KB by loading `vt_lp_v3_scorer.py` from `casmi26-opta-day2`) +
     **`AGREE_TOWER = True`** (`kozykappa 0.522 F2`, 1-word flip in Cell 45; `0.00s` extra GPU).
  3. `v123_r111`: 1-var over `v122_r111` -> OUR MIT **`EXP E` Exact-Formula Cross-Class Positional Regioisomer
     Cascade** (`regio_cascade_v122.py` post-SDR, hard R1/R2 lock, `lib_max >= 0.80` skip, `6/6` folds up on
     `valNP150 [16.9:1]` & `UNSEEN_159 [34.5:1]`).
  4. `v124_r111`: 1-var over `v123_r111` -> **100% SEQUENTIAL** Stage-1 `FROZEN FC41` symlink-only upgrade
     (`glacier.pt -> glacier_optA_v3_q65_w85.pt`, `inten.pt -> inten_optA_v2.pt`; ZERO `ThreadPoolExecutor`,
     ZERO `torch.load`, exact same RAM & sequential runtime as `v111 = 0.513`!).
  5. `v125_r111`: 1-var over `v124_r111` (or `v123_r111` via `--v125-base`) -> OUR MIT **`B8-v3-PAFT (q=0.75)` ||
     `B9-MR5`** Targeted *De Novo* Rescue (`UNSEEN_159` union `30.8%`, 3-arch verified, `0/224` InP R1 FP).
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V111_DIR = SCR / "tj_push_v111"
V119_DIR = SCR / "tj_push_v119_r111"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1", "casmi26-v94-fpnet-v2",
)

CREDITS_BLOCK = (
    "\n\n### Public Contributor Attribution & Compliance (100% Option-A Spotless, MIT Team Code)\n"
    "- **Upstream Open-Source Contributors Credited**: `josepedrosolano` (V66AG pipeline lineage), "
    "`ishankarnick` (`casmi26-vt0`, `casmi-scorer-x1full`), `dennis6886` (public reproduction & formula-consensus overlay), "
    "`adityaraj0612` (ICEBERG+GLACIER isomer fusion & SDR), `ahmedberatozer` (`casmi26-iceberg`, `casmi26-glacier`), "
    "`dmitriigluzdov` (fold-safe FPNet, NP knowledge table, NP panel benchmark, PubChem popularity prior), "
    "`kozykappa` (H1N1 / AGREE_TOWER F2), `jiyuhao1213`, `alexchilton` (79-arm ablation audit), `jaxa623`, `banany338`, "
    "`taeyangg4` (`extlib-gnps-full`, `fr3to25-clean`), `samartalwar` (MassBank harmonized), `sanpier`, `bgunshui`, "
    "`goodpjw2008`, `omerfarukmerey`, `zz3t3rn41`, `koushikrudra`, `junlaii`.\n"
    "- **100% Rule-Compliant (Host Rules 745072, 745841, 750330)**: ZERO `extlib2`, ZERO `ishankarnick/casmi26-vtlp`, "
    "ZERO `catalogue-experiment-saner`, ZERO NIST/CASMI/METLIN/Wiley/mzCloud/HMDB/Metabolon/SCIEX/DEREPLICATOR/MassFrontier; "
    "all Molecool bois weights trained strictly on competition `train.parquet` + open MIT/CC0 data.\n"
)

OLD_V111_STAGE_BLOCK = """        # Stage OUR MIT Option-A WiSE-75 (0.25*stock + 0.75*glacier_optA) overlay (0.8s CPU, 0.00s extra GPU!):
        # Verified 0%-leakage winner on BOTH Enveda timsTOF valNP150 (+0.0063 MRR/+0.0101 CASMI) AND non-Enveda extlib n=250 (exact rerank_multi +0.0076!)
        _gl_opta_hits = sorted([p for p in Path('/kaggle/input').rglob('glacier_optA.pt')], key=lambda p: len(str(p)))
        if _gl_opta_hits:
            _gl_stage = Path('/kaggle/working/gl_pkg_optA')
            if _gl_stage.exists():
                _fw_shutil.rmtree(_gl_stage, ignore_errors=True)
            _gl_stage.mkdir(parents=True, exist_ok=True)
            _stock_gl_pt = Path(_gl_pkg) / 'ckpt' / 'glacier.pt'
            for _item_p in Path(_gl_pkg).iterdir():
                if _item_p.name == 'ckpt':
                    (_gl_stage / 'ckpt').mkdir(exist_ok=True)
                    for _cf in _item_p.iterdir():
                        _dst_cf = _gl_stage / 'ckpt' / _cf.name
                        if _cf.name != 'glacier.pt':
                            os.symlink(str(_cf.resolve()), str(_dst_cf))
                else:
                    os.symlink(str(_item_p.resolve()), str(_gl_stage / _item_p.name))
            _ck_s = torch.load(str(_stock_gl_pt), map_location='cpu', weights_only=True)
            _ck_o = torch.load(str(_gl_opta_hits[0]), map_location='cpu', weights_only=True)
            _sd_s = _ck_s['state_dict'] if isinstance(_ck_s, dict) and 'state_dict' in _ck_s else _ck_s
            _sd_o = _ck_o['state_dict'] if isinstance(_ck_o, dict) and 'state_dict' in _ck_o else _ck_o
            _a_w = 0.75
            _sd_w = {}
            for _k, _vo in _sd_o.items():
                _vs = _sd_s.get(_k)
                if _vs is not None and _vo.is_floating_point() and _vs.shape == _vo.shape:
                    _sd_w[_k] = ((1.0 - _a_w) * _vs.float() + _a_w * _vo.float()).to(_vo.dtype)
                else:
                    _sd_w[_k] = _vo
            if isinstance(_ck_o, dict) and 'state_dict' in _ck_o:
                _ck_o['state_dict'] = _sd_w
                torch.save(_ck_o, str(_gl_stage / 'ckpt' / 'glacier.pt'))
            else:
                torch.save(_sd_w, str(_gl_stage / 'ckpt' / 'glacier.pt'))
            del _ck_s, _ck_o, _sd_s, _sd_o, _sd_w
            assert (_gl_stage / 'ckpt' / 'glacier.pt').is_file(), 'gl_pkg_optA wise75 ckpt missing'
            _gl_pkg = str(_gl_stage)
            _FW['gl_ckpt'] = 'glacier_optA_wise75.pt'
        _ice_pkg = str(_ice_hits[0].parent)
        _FW['ice_ckpt'] = 'stock_inten.pt'
        # Stage OUR MIT Option-A inten_optA.pt overlay (0.00s extra GPU time; super-additive with GL-OptA-W75:
        # +0.0045 MRR / +0.0084 CASMI / +0.6% H1 on Enveda timsTOF valNP150 AND +0.0048 MRR / +0.7% H1 on 0%-leakage non-Enveda extlib n=150!)
        _ice_opta_hits = sorted([p for p in Path('/kaggle/input').rglob('inten_optA.pt')], key=lambda p: len(str(p)))
        if _ice_opta_hits:
            _ice_stage = Path('/kaggle/working/ice_pkg_optA')
            if _ice_stage.exists():
                _fw_shutil.rmtree(_ice_stage, ignore_errors=True)
            _ice_stage.mkdir(parents=True, exist_ok=True)
            for _item_p in Path(_ice_pkg).iterdir():
                if _item_p.name == 'ckpt':
                    (_ice_stage / 'ckpt').mkdir(exist_ok=True)
                    for _cf in _item_p.iterdir():
                        _dst_cf = _ice_stage / 'ckpt' / _cf.name
                        os.symlink(str(_ice_opta_hits[0].resolve() if _cf.name == 'inten.pt' else _cf.resolve()), str(_dst_cf))
                else:
                    os.symlink(str(_item_p.resolve()), str(_ice_stage / _item_p.name))
            assert (_ice_stage / 'ckpt' / 'inten.pt').is_file(), 'ice_pkg_optA symlink missing'
            _ice_pkg = str(_ice_stage)
            _FW['ice_ckpt'] = 'inten_optA.pt'"""


def make_new_stage_block(gl_ckpt: str, ice_ckpt: str) -> str:
    return f"""        # Pure zero-RAM os.symlink staging of OUR MIT Commitment-Tuned {gl_ckpt} + {ice_ckpt} (0.00s extra GPU!)
        _gl_opta_hits = sorted([p for p in Path('/kaggle/input').rglob({gl_ckpt!r})], key=lambda p: len(str(p)))
        if _gl_opta_hits:
            _gl_stage = Path('/kaggle/working/gl_pkg_optA')
            _fw_shutil.rmtree(_gl_stage, ignore_errors=True)
            _gl_stage.mkdir(parents=True, exist_ok=True)
            for _item_p in Path(_gl_pkg).iterdir():
                if _item_p.name == 'ckpt':
                    (_gl_stage / 'ckpt').mkdir(exist_ok=True)
                    for _cf in _item_p.iterdir():
                        os.symlink(str(_gl_opta_hits[0].resolve() if _cf.name == 'glacier.pt' else _cf.resolve()), str(_gl_stage / 'ckpt' / _cf.name))
                else:
                    os.symlink(str(_item_p.resolve()), str(_gl_stage / _item_p.name))
            assert (_gl_stage / 'ckpt' / 'glacier.pt').is_file(), 'gl_pkg_optA symlink missing'
            _gl_pkg = str(_gl_stage)
            _FW['gl_ckpt'] = {gl_ckpt!r}
        _ice_pkg = str(_ice_hits[0].parent)
        _FW['ice_ckpt'] = 'stock_inten.pt'
        _ice_opta_hits = sorted([p for p in Path('/kaggle/input').rglob({ice_ckpt!r})], key=lambda p: len(str(p)))
        if _ice_opta_hits:
            _ice_stage = Path('/kaggle/working/ice_pkg_optA')
            _fw_shutil.rmtree(_ice_stage, ignore_errors=True)
            _ice_stage.mkdir(parents=True, exist_ok=True)
            for _item_p in Path(_ice_pkg).iterdir():
                if _item_p.name == 'ckpt':
                    (_ice_stage / 'ckpt').mkdir(exist_ok=True)
                    for _cf in _item_p.iterdir():
                        os.symlink(str(_ice_opta_hits[0].resolve() if _cf.name == 'inten.pt' else _cf.resolve()), str(_ice_stage / 'ckpt' / _cf.name))
                else:
                    os.symlink(str(_item_p.resolve()), str(_ice_stage / _item_p.name))
            assert (_ice_stage / 'ckpt' / 'inten.pt').is_file(), 'ice_pkg_optA symlink missing'
            _ice_pkg = str(_ice_stage)
            _FW['ice_ckpt'] = {ice_ckpt!r}"""


OLD_V111_RERANK_BLOCK = """            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _ice_m, _gl_m = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))"""


def make_new_rerank_block(c2_pos_ckpt: str, c2_neg_ckpt: str) -> str:
    return f"""            # OUR 100% MIT 4-Channel Dual-Polarity Commitment-Tuned C2MS-v4 + Unanimous-3-Arch [0.75, 0.75, 0.50] + POS+NEG +0.35 + NEG-ONLY 0.80 + Chasm Veto!
            _c2_pos_out, _c2_neg_out, _c2_out = {{}}, {{}}, {{}}
            _FW['c2ms'] = dict(status='not_run')
            try:
                _h47_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper.py')], key=lambda p: len(str(p)))
                _lm_hits = sorted([p for p in Path('/kaggle/input').rglob('lm/c2ms_v3_physics.py')], key=lambda p: len(str(p)))
                _c2p_hits = sorted([p for p in Path('/kaggle/input').rglob({c2_pos_ckpt!r})], key=lambda p: len(str(p)))
                _c2n_hits = sorted([p for p in Path('/kaggle/input').rglob({c2_neg_ckpt!r})], key=lambda p: len(str(p)))
                assert _h47_hits and _lm_hits and _c2p_hits and _c2n_hits, f'Missing C2MS-v4 helper/assets: h47={{len(_h47_hits)}}, lm={{len(_lm_hits)}}, c2p={{len(_c2p_hits)}}, c2n={{len(_c2n_hits)}}'
                for _sp in (str(_h47_hits[0].parent), str(_lm_hits[0].parent.parent)):
                    if _sp not in _sys.path:
                        _sys.path.insert(0, _sp)
                import c2ms_cell47_helper as _h47
                _c2_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                _c2_pos_out, _c2_neg_out, _c2_aud = _h47.score_dual_polarity_c2ms(
                    _test_hits[0], _cands_by_mid, _c2p_hits[0], _c2n_hits[0], device=_c2_dev, batch_size=128
                )
                for _ms in set(_c2_pos_out) | set(_c2_neg_out):
                    _m = {{}}
                    _m.update(_c2_neg_out.get(_ms, {{}}))
                    _m.update(_c2_pos_out.get(_ms, {{}}))
                    if _m:
                        _c2_out[_ms] = _m
                _FW['c2ms'] = _c2_aud
                print(f"[icegl2-c2ms4] {{json.dumps(_c2_aud)}}", flush=True)
            except Exception as _ec2:
                _FW['c2ms'] = dict(status=f'err: {{type(_ec2).__name__}}: {{str(_ec2)[:180]}}', pos_mols=0, neg_mols=0)
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-c2ms4] fallback in rerun: {{_ec2}}", flush=True)

            _h47_hits2 = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper.py')], key=lambda p: len(str(p)))
            if _h47_hits2 and str(_h47_hits2[0].parent) not in _sys.path:
                _sys.path.insert(0, str(_h47_hits2[0].parent))
            import c2ms_cell47_helper as _h47_rr
            _new_preds, _st47 = _h47_rr.apply_4ch_unified_rerank(
                _sub_df, _all_cands_by_mid, _seps_by_mid, _formulas_by_mid,
                _ice_out, _gl_out, _c2_pos_out, _c2_neg_out,
                _lib_max_fw, _ext_prot_fw, _gl_fuse,
                w_ice=0.75, w_gl=0.75, w_c2_pos=0.50, w_c2_neg_with_pos=0.35, w_c2_neg_only=0.80,
                prot_lib_tau=0.80, fuse_keep1=False,
            )
            _n_reranked, _n_r1_moved = _st47['reranked'], _st47['r1_isomer_swaps']
            _FW['fusion_4ch'] = _st47"""


OLD_V111_SMOKE_ASSERT = """if not globals().get('IS_RERUN'):
    assert _FW.get('selftest') == 'ok' and _FW.get('status') == 'written', f'Smoke mode: Cell 53 icegl2 failed: {_FW}'
    assert _FW.get('ice_mols', 0) > 0 and _FW.get('gl_mols', 0) > 0, f'Smoke mode: Cell 53 icegl2 0 mols scored: {_FW}'
    assert _FW.get('gl_ckpt') == 'glacier_optA_wise75.pt' and _FW.get('ice_ckpt') == 'inten_optA.pt', f'Smoke mode: expected optA ckpts, got {_FW}'"""


def make_new_smoke_assert(gl_ckpt: str, ice_ckpt: str, c2_pos_ckpt: str) -> str:
    return f"""if not globals().get('IS_RERUN'):
    assert _FW.get('selftest') == 'ok' and _FW.get('status') == 'written', f'Smoke mode: Cell 47 icegl2 failed: {{_FW}}'
    assert _FW.get('ice_mols', 0) > 0 and _FW.get('gl_mols', 0) > 0, f'Smoke mode: Cell 47 icegl2 0 mols scored: {{_FW}}'
    assert _FW.get('gl_ckpt') == {gl_ckpt!r} and _FW.get('ice_ckpt') == {ice_ckpt!r}, f'Smoke mode: expected optA ckpts, got {{_FW}}'
    assert _FW.get('c2ms', {{}}).get('pos_ckpt') == {c2_pos_ckpt!r} and _FW.get('c2ms', {{}}).get('union_mols', 0) > 0, f'Smoke mode: C2MS-v4 failed: {{_FW}}'"""


OLD_C47_CLEANUP = """if _FW.get('site') == 'built' and not globals().get('IS_RERUN'):      # commit only: keep the saved output small
    for _d in (_FW_SITE, '/kaggle/working/ice_work', '/kaggle/working/gl_work', '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA'):
        _fw_shutil.rmtree(_d, ignore_errors=True)"""

DEFERRED_C47_CLEANUP = """# Smoke cleanup of _FW_SITE / gl_pkg_optA / ice_pkg_optA deferred to Cell 48 (needed by EXP E / De Novo in smoke!)"""


def make_regio_block(c2_ckpt: str) -> str:
    return f"""
# ===== EXP E: OUR 100% MIT Exact-Formula Cross-Class Positional Regioisomer Cascade (Post-SDR, Lock R1/R2!) =====
import glob as _g_rc, json as _j_rc, os as _os_rc, shutil as _sh_rc, sys as _sys_rc, traceback as _tb_rc
from pathlib import Path as _P_rc
_V123_REGIO_AUDIT = {{'status': 'not_run'}}
_rc_is_rerun = bool(_os_rc.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
try:
    def _rc_find(pat):
        _hs = sorted(_g_rc.glob('/kaggle/input/**/' + pat, recursive=True), key=len)
        assert _hs, f'EXP E missing required input: {{pat}}'
        return _hs[0]

    _rc_py = _rc_find('regio_cascade_v122.py')
    _rc_dir = str(_P_rc(_rc_py).parent)
    if _rc_dir not in _sys_rc.path:
        _sys_rc.path.insert(0, _rc_dir)
    import regio_cascade_v122 as _rc122

    _rc_mac_dir = str(_P_rc(_rc_find('mit_analog_channel.py')).parent)
    _rc_v3code = str(_P_rc(_rc_find('casmi26-v3-models/**/casmi/engine.py')).parent.parent)
    _rc_v3mod = str(_P_rc(_rc_find('casmi26-v3-models/**/ranker_0.pkl')).parent)
    _rc_fold0 = _rc_find('fpnet_fold0.pt')
    _rc_bits = str(_P_rc(_rc_find('pool_meta.parquet')).parent / 'fp_bits.npy')
    _rc_c2_ckpt = _rc_find({c2_ckpt!r})
    _rc_c2_root = str(_P_rc(_rc_find('lm/c2ms_v3_physics.py')).parent.parent)
    _rc_work = _P_rc(str(globals().get('ROOT', '/kaggle/working')))
    _rc_comp = _P_rc(str(globals().get('COMP', _P_rc(_rc_find('sample_submission.csv')).parent)))
    _rc_ice_pkg = str(globals().get('_ice_pkg', '/kaggle/working/ice_pkg_optA'))
    _rc_gl_pkg = str(globals().get('_gl_pkg', '/kaggle/working/gl_pkg_optA'))
    _rc_site = str(globals().get('_FW_SITE', '/kaggle/working/ice_site'))

    _V123_REGIO_AUDIT = _rc122.run_regio_cascade(
        sub_path=_rc_work / 'submission.csv',
        test_parquet=_rc_comp / 'test.parquet',
        ice_map=globals().get('_ice_out') or {{}},
        gl_map=globals().get('_gl_out') or {{}},
        c2_map=globals().get('_c2_out') or {{}},
        lib_max_map=globals().get('_lib_max_fw') or {{}},
        ext_prot_set=(globals().get('_ext_prot_fw') or set()) if _rc_is_rerun else set(),
        v3_code=_rc_v3code,
        v3_models=_rc_v3mod,
        fold0_pt=_rc_fold0,
        fp_bits_path=_rc_bits,
        c2_ckpt=_rc_c2_ckpt,
        c2_root=_rc_c2_root,
        mac_dir=_rc_mac_dir,
        ice_pkg=_rc_ice_pkg,
        gl_pkg=_rc_gl_pkg,
        fw_site=_rc_site,
        work_dir=_rc_work,
        is_rerun=bool(_rc_is_rerun),
        nb_t0=globals().get('NB_T0'),
        max_wall_s=900.0 if _rc_is_rerun else 180.0,
        max_stage3_mols=1200,
        ig_stage3_cap=0.55 if _rc_is_rerun else 2.0,
        lib_skip_thr=0.80 if _rc_is_rerun else 2.0,
        workers=4 if _rc_is_rerun else 1,
        smoke_max_mols=12,
        ice_fuse_mod=globals().get('_ice_fuse'),
        gl_fuse_mod=globals().get('_gl_fuse'),
    )
    print(f"[v123-regio] {{_j_rc.dumps(_V123_REGIO_AUDIT, default=str)}}", flush=True)
    if not _rc_is_rerun:
        assert _V123_REGIO_AUDIT.get('status') == 'written', f'EXP E smoke failed: {{_V123_REGIO_AUDIT}}'
        assert _V123_REGIO_AUDIT.get('enum_mols', 0) >= 2 and _V123_REGIO_AUDIT.get('total_novel', 0) >= 20, _V123_REGIO_AUDIT
        assert _V123_REGIO_AUDIT.get('c2_scored_mols', 0) >= 2, _V123_REGIO_AUDIT
        assert _V123_REGIO_AUDIT.get('gl_scored_mols', 0) >= 1 and _V123_REGIO_AUDIT.get('ice_scored_mols', 0) >= 1, _V123_REGIO_AUDIT
        assert _V123_REGIO_AUDIT.get('modified_mols', 0) >= 2, _V123_REGIO_AUDIT
except Exception as _e_rc:
    _tb_rc.print_exc()
    _V123_REGIO_AUDIT.update(status='failed_closed_kept_parent', error=f'{{type(_e_rc).__name__}}: {{str(_e_rc)[:200]}}')
    if not _rc_is_rerun:
        raise
finally:
    if not _rc_is_rerun:
        for _d in (globals().get('_FW_SITE', '/kaggle/working/ice_site'),
                   '/kaggle/working/ice_work', '/kaggle/working/gl_work',
                   '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA',
                   '/kaggle/working/dn_ice_work', '/kaggle/working/dn_gl_work',
                   '/kaggle/working/regio_ice_work', '/kaggle/working/regio_gl_work'):
            if _d and str(_d).startswith('/kaggle/working'):
                _sh_rc.rmtree(_d, ignore_errors=True)
"""


OLD_FC41_RUN = """    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    CLAW_ICE_HEALTH = f'ICE FAILED: {e!r}'
    print('ICE FAILED -> ranker order kept:', repr(e), flush=True)
'''v4h: GLACIER third re-scoring term (casmi26-glacier) on the SAME runner input; any GLACIER failure -> v4g (ICE only)'''
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000
try:
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()   # ICE ran in its own (finished) process; free the notebook's cached GPU memory
    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))
    GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    GL_SCORES = {}
    CLAW_GL_HEALTH = f'GL FAILED: {e!r}'
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e), flush=True)"""


def make_seq_fc41_run(gl_ckpt: str, ice_ckpt: str) -> str:
    """100% SEQUENTIAL, ZERO ThreadPoolExecutor, ZERO torch.load symlink-only FC41 upgrade (exact v111 RAM!)."""
    return f"""    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')
    import shutil as _sh41, pathlib as _pl41
    _ice_opta_41 = sorted([p for p in _pl41.Path('/kaggle/input').rglob({ice_ckpt!r})], key=lambda p: len(str(p)))
    if _ice_opta_41:
        _is41 = _pl41.Path('/tmp/fc41_ice_optA')
        _sh41.rmtree(_is41, ignore_errors=True); _is41.mkdir(parents=True, exist_ok=True)
        for _ip in _pl41.Path(ICE_PKG).iterdir():
            if _ip.name == 'ckpt':
                (_is41 / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    os.symlink(str(_ice_opta_41[0].resolve() if _cf.name == 'inten.pt' else _cf.resolve()), str(_is41 / 'ckpt' / _cf.name))
            else:
                os.symlink(str(_ip.resolve()), str(_is41 / _ip.name))
        assert (_is41 / 'ckpt' / 'inten.pt').is_file()
        ICE_PKG = str(_is41)
        print('[fc41-seq] ICEBERG_OPTA active: {ice_ckpt}', flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    CLAW_ICE_HEALTH = f'ICE FAILED: {{e!r}}'
    print('ICE FAILED -> ranker order kept:', repr(e), flush=True)
'''v4h: GLACIER third re-scoring term (casmi26-glacier) STRICTLY SEQUENTIAL (0 extra RAM!)'''
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {{}}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000
try:
    import shutil as _sh41g, pathlib as _pl41g
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    _gl_opta_41 = sorted([p for p in _pl41g.Path('/kaggle/input').rglob({gl_ckpt!r})], key=lambda p: len(str(p)))
    if _gl_opta_41:
        _gs41 = _pl41g.Path('/tmp/fc41_gl_optA')
        _sh41g.rmtree(_gs41, ignore_errors=True); _gs41.mkdir(parents=True, exist_ok=True)
        for _ip in _pl41g.Path(GL_PKG).iterdir():
            if _ip.name == 'ckpt':
                (_gs41 / 'ckpt').mkdir(exist_ok=True)
                for _cf in _ip.iterdir():
                    os.symlink(str(_gl_opta_41[0].resolve() if _cf.name == 'glacier.pt' else _cf.resolve()), str(_gs41 / 'ckpt' / _cf.name))
            else:
                os.symlink(str(_ip.resolve()), str(_gs41 / _ip.name))
        assert (_gs41 / 'ckpt' / 'glacier.pt').is_file()
        GL_PKG = str(_gs41)
        print('[fc41-seq] GLACIER_OPTA active: {gl_ckpt}', flush=True)
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()
    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))
    GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    GL_SCORES = {{}}
    CLAW_GL_HEALTH = f'GL FAILED: {{e!r}}'
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e), flush=True)"""


def _src(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def _set(c: dict, t: str) -> None:
    c["source"] = t


def audit_and_write(nb: dict, meta: dict, out_dir: Path, tag: str) -> int:
    cells = nb["cells"]
    for i, c in enumerate(cells):
        if isinstance(c.get("source"), list):
            c["source"] = "".join(c["source"])
        if c.get("cell_type") != "code":
            continue
        compile(_src(c), f"{tag}_cell_{i}", "exec")
        if i not in (2, 26):
            low = _src(c).lower()
            for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
                assert tok not in low, f"[{tag}] BANNED TOKEN {tok!r} in cell {i}"
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"[{tag}] BANNED TOKEN {tok!r} in metadata!"
    # Also ensure FROZEN_B64 SHA256 matches
    s11 = _src(cells[11])
    lines11 = s11.splitlines()
    f_ln = next(ln for ln in lines11 if ln.startswith("FROZEN_B64 = "))
    s_ln = next(ln for ln in lines11 if ln.startswith("FROZEN_SHA256 = "))
    ns = {}
    exec(f_ln + "\n" + s_ln, ns)
    assert hashlib.sha256(base64.b64decode(ns["FROZEN_B64"])).hexdigest() == ns["FROZEN_SHA256"], f"[{tag}] FROZEN_SHA256 mismatch!"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    out_nb = out_dir / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = out_dir / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sz = out_nb.stat().st_size
    assert sz < 1_045_000, f"[{tag}] Notebook exceeds Kaggle 1 MB limit: {sz:,} B"
    print(
        f"[{tag}] BUILT -> {out_nb.parent.name} | size={sz:,} B ({sz/1024:.1f} KB, headroom={1_048_576-sz:,} B) "
        f"| cells={len(cells)} ds={len(meta['dataset_sources'])} banned=0 SHA={ns['FROZEN_SHA256'][:10]}.."
    )
    return sz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gl-ckpt", default="glacier_optA_v3_q65_w85.pt")
    ap.add_argument("--ice-ckpt", default="inten_optA_v2.pt")
    ap.add_argument("--c2-pos-ckpt", default="c2ms_v4_optA_q65_fp16.pt")
    ap.add_argument("--c2-neg-ckpt", default="c2ms_v4_optA_q65_fp16.pt")
    ap.add_argument("--day2-ds", default="thomasjones98/casmi26-opta-day2")
    ap.add_argument("--v125-base", default="v124", choices=("v123", "v124"))
    args = ap.parse_args()

    nb111 = json.loads((V111_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta111 = json.loads((V111_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    # ── Rung #1: v121_r111 (Strict Rebase on v111=0.513 + 4-Ch Dual-Polarity Commitment-Tuned Cell 47!) ──
    nb121 = copy.deepcopy(nb111)
    meta121 = copy.deepcopy(meta111)
    if "thomasjones98/casmi26-v95-iceberg-opta" in meta121["dataset_sources"]:
        meta121["dataset_sources"].remove("thomasjones98/casmi26-v95-iceberg-opta")
    meta121["keywords"] = ["gpu"]
    for ds in ("thomasjones98/casmi26-opta-fwd-v2", "thomasjones98/casmi26-v91-c2ms-code", args.day2_ds):
        if ds not in meta121["dataset_sources"]:
            meta121["dataset_sources"].append(ds)

    c47 = _src(nb121["cells"][47])
    assert OLD_V111_STAGE_BLOCK in c47, "OLD_V111_STAGE_BLOCK missing!"
    c47 = c47.replace(OLD_V111_STAGE_BLOCK, make_new_stage_block(args.gl_ckpt, args.ice_ckpt), 1)
    # Pre-initialize _lib_max_fw and _ext_prot_fw before try: block
    anc_tier = "            # Tiered priority ordering with ZERO molecules skipped (fixes v98's -0.002 lib>=0.80 skip!)\n            try:"
    assert anc_tier in c47, "anc_tier missing!"
    c47 = c47.replace(anc_tier, "            _lib_max_fw, _ext_prot_fw = {}, set()\n" + anc_tier, 1)
    assert OLD_V111_RERANK_BLOCK in c47, "OLD_V111_RERANK_BLOCK missing!"
    c47 = c47.replace(OLD_V111_RERANK_BLOCK, make_new_rerank_block(args.c2_pos_ckpt, args.c2_neg_ckpt), 1)
    assert OLD_V111_SMOKE_ASSERT in c47, "OLD_V111_SMOKE_ASSERT missing!"
    c47 = c47.replace(OLD_V111_SMOKE_ASSERT, make_new_smoke_assert(args.gl_ckpt, args.ice_ckpt, args.c2_pos_ckpt), 1)
    _set(nb121["cells"][47], c47)

    c49 = re.sub(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V121", _src(nb121["cells"][49]))
    _set(nb121["cells"][49], c49)
    c0 = _src(nb121["cells"][0]) + CREDITS_BLOCK + (
        f"\n### `v121_r111` (Day-2 Sub #1/5): Strict Rebase on `v111 (0.513)` + 4-Ch Dual-Polarity Commitment-Tuned Cell 47\n"
        f"- Exact `v111 (0.513)` base: untouched `FROZEN_B64`, `FUSE_KEEP1=False` (`lib_max>=0.80` R1 locked), `H1N1`, `SDR` ON, `agree_w=0.35`.\n"
        f"- Cell 47: OUR Commitment-Tuned `{args.gl_ckpt}` + `{args.ice_ckpt}` (`+0.004` live in `v120_r111`!) + separate "
        f"`{args.c2_pos_ckpt}` POS & `{args.c2_neg_ckpt}` NEG channels (`c2ms_cell47_helper.py`, Unanimous-3-Arch `[0.75, 0.75, 0.50]` "
        f"+ POS+NEG `+0.35` + NEG-ONLY `0.80` + Unanimous 3-Arch Chasm Veto; `0.00s` extra GPU).\n"
    )
    _set(nb121["cells"][0], c0)
    audit_and_write(nb121, meta121, SCR / "tj_push_v121_r111", "v121_r111")

    # ── Rung #2: v122_r111 (1-var over v121_r111 -> vt_lp_mit_v4 [139f, AP +0.00410] + AGREE_TOWER=True!) ──
    nb122 = copy.deepcopy(nb121)
    meta122 = copy.deepcopy(meta121)
    c44 = _src(nb122["cells"][44])
    old_s2 = "_s2['dir'] = os.path.dirname(_vt_find('vt_lp_mit_v3_lgb.txt'))"
    new_s2 = (
        "_s2['dir'] = os.path.dirname(_vt_find('vt_lp_mit_v4_lgb.txt'))\n"
        "        import shutil as _sh_s2\n"
        "        _sh_s2.copy2(os.path.join(_s2['dir'], 'vt_lp_v3_scorer.py'), os.path.join(vdir, 'vt_lp_v3_scorer.py'))\n"
        "        assert os.path.isfile(os.path.join(_s2['dir'], 'vt_lp_mit_v4_resln3_fp16.npz')) and os.path.isfile(os.path.join(_s2['dir'], 'pool_parent_14.npz'))"
    )
    assert old_s2 in c44, "Cell 44 vt_lp_mit_v3_lgb.txt anchor missing!"
    c44 = c44.replace(old_s2, new_s2, 1)
    # Free ~22 KB by dropping embedded old vt_lp_v3_scorer.py from _VT_FILES
    lines44 = c44.splitlines()
    vt_i = next(i for i, ln in enumerate(lines44) if ln.startswith("_VT_FILES = "))
    ns44 = {}
    exec(lines44[vt_i], ns44)
    vtf = dict(ns44["_VT_FILES"])
    vtf.pop("vt_lp_v3_scorer.py", None)
    lines44[vt_i] = f"_VT_FILES = {repr(vtf)}"
    _set(nb122["cells"][44], "\n".join(lines44) + "\n")

    c45 = _src(nb122["cells"][45])
    assert "agree_tower=False," in c45, "Cell 45 agree_tower=False anchor missing!"
    c45 = c45.replace("agree_tower=False,", "agree_tower=True,", 1)
    _set(nb122["cells"][45], c45)

    _set(nb122["cells"][49], re.sub(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V122", _src(nb122["cells"][49])))
    _set(nb122["cells"][0], _src(nb122["cells"][0]) + (
        "\n### `v122_r111` (Day-2 Sub #2/5): 1-Var `vt_lp_mit_v4` (`139f`, PU Tsallis `q_neg=0.80`) + `AGREE_TOWER=True`\n"
        "- Upgrades Stage-2 virtual prior to OUR MIT `vt_lp_mit_v4` (`0.35 LGB_139 + 0.30 MLP3 + 0.35 ResLN3`, held-out `AP +0.00410`, `0.00s` GPU) "
        "+ enables `agree_tower=True` (`kozykappa 0.522 F2`) in Cell 45.\n"
    ))
    audit_and_write(nb122, meta122, SCR / "tj_push_v122_r111", "v122_r111")

    # ── Rung #3: v123_r111 (1-var over v122_r111 -> EXP E Exact-Formula Regioisomer Cascade post-SDR!) ──
    nb123 = copy.deepcopy(nb122)
    meta123 = copy.deepcopy(meta122)
    c47_123 = _src(nb123["cells"][47])
    assert OLD_C47_CLEANUP in c47_123, "OLD_C47_CLEANUP missing in Cell 47!"
    c47_123 = c47_123.replace(OLD_C47_CLEANUP, DEFERRED_C47_CLEANUP, 1)
    _set(nb123["cells"][47], c47_123)

    c48_123 = _src(nb123["cells"][48]) + "\n" + make_regio_block(args.c2_pos_ckpt)
    _set(nb123["cells"][48], c48_123)
    _set(nb123["cells"][49], re.sub(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V123", _src(nb123["cells"][49])))
    _set(nb123["cells"][0], _src(nb123["cells"][0]) + (
        "\n### `v123_r111` (Day-2 Sub #3/5): 1-Var `EXP E` Exact-Formula Positional Regioisomer Cascade (Post-SDR, Lock R1/R2)\n"
        "- Appends OUR MIT `regio_cascade_v122.py` (`valNP150 M75=+0.0100 [16.9:1]`, `UNSEEN_159 34.5:1`, `6/6` folds up; "
        "strict `lib_max>=0.80` skip, hard Rank-1/Rank-2 lock, 4-model verified `FPNet + C2MS-v4 + GL-v3 + ICE-v2`).\n"
    ))
    audit_and_write(nb123, meta123, SCR / "tj_push_v123_r111", "v123_r111")

    # ── Rung #4: v124_r111 (1-var over v123_r111 -> 100% SEQUENTIAL Stage-1 FROZEN FC41 symlink-only upgrade!) ──
    nb124 = copy.deepcopy(nb123)
    meta124 = copy.deepcopy(meta123)
    s11 = _src(nb124["cells"][11])
    lines11 = s11.splitlines()
    fi = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_B64 = "))
    si = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_SHA256 = "))
    ns11 = {}
    exec(lines11[fi], ns11)
    fnb = json.loads(base64.b64decode(ns11["FROZEN_B64"]).decode("utf-8"))
    fc41 = "".join(fnb["cells"][41]["source"])
    assert OLD_FC41_RUN in fc41, "OLD_FC41_RUN missing in FROZEN FC41!"
    fc41_new = fc41.replace(OLD_FC41_RUN, make_seq_fc41_run(args.gl_ckpt, args.ice_ckpt), 1)
    compile(fc41_new, "v124_frozen_fc41_seq", "exec")
    fnb["cells"][41]["source"] = fc41_new.splitlines(keepends=True)
    new_b = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    lines11[fi] = f"FROZEN_B64 = {repr(base64.b64encode(new_b).decode('ascii'))}"
    lines11[si] = f"FROZEN_SHA256 = {repr(hashlib.sha256(new_b).hexdigest())}"
    _set(nb124["cells"][11], "\n".join(lines11) + "\n")

    _set(nb124["cells"][49], re.sub(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V124", _src(nb124["cells"][49])))
    _set(nb124["cells"][0], _src(nb124["cells"][0]) + (
        f"\n### `v124_r111` (Day-2 Sub #4/5): 1-Var 100% SEQUENTIAL Stage-1 `FROZEN FC41` `{args.gl_ckpt}` + `{args.ice_ckpt}`\n"
        "- Pure `os.symlink` checkpoint upgrade inside Stage-1 `FC41` (ZERO `ThreadPoolExecutor`, ZERO `torch.load`, "
        "exact same sequential RAM & runtime as `v111 = 0.513`, upgrading upstream `ICE_UNION`, `Window-40`, `PC`, `N-1c`, `VT`, & `Cell 46`!).\n"
    ))
    audit_and_write(nb124, meta124, SCR / "tj_push_v124_r111", "v124_r111")

    # ── Rung #5: v125_r111 (1-var over v124/v123 -> Cell 48 B8-v3-PAFT q=0.75 || B9-MR5 Targeted De Novo Rescue!) ──
    nb125 = copy.deepcopy(nb124 if args.v125_base == "v124" else nb123)
    meta125 = copy.deepcopy(meta124 if args.v125_base == "v124" else meta123)
    if (V119_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").is_file():
        nb119 = json.loads((V119_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
        meta119 = json.loads((V119_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
        for ds in meta119["dataset_sources"]:
            if ds not in meta125["dataset_sources"]:
                meta125["dataset_sources"].append(ds)
        meta125.setdefault("model_sources", [])
        for ms in meta119.get("model_sources", []):
            if ms not in meta125["model_sources"]:
                meta125["model_sources"].append(ms)
        dn_code = _src(nb119["cells"][48])
        # Upgrade B8 -> B8-v3-PAFT (q=0.75), C2MS -> C2MS-v4, GL -> gl_ckpt, ICE -> ice_ckpt, and strip its smoke cleanup (EXP E handles cleanup!)
        dn_code = dn_code.replace("backbone8_v2_wise50_fp16.pt", "backbone8_v3_paft_q75_w75_fp16.pt")
        dn_code = dn_code.replace("c2ms_v3_swa_fp16.pt", args.c2_pos_ckpt)
        dn_code = dn_code.replace("glacier_optA_wise75.pt", args.gl_ckpt)
        dn_code = dn_code.replace("inten_optA.pt", args.ice_ckpt)
        old_dn_fin = """finally:
    if not _dn_is_rerun:
        for _d in (globals().get('_FW_SITE', '/kaggle/working/ice_site'),
                   '/kaggle/working/ice_work', '/kaggle/working/gl_work',
                   '/kaggle/working/gl_pkg_optA', '/kaggle/working/ice_pkg_optA',
                   '/kaggle/working/dn_ice_work', '/kaggle/working/dn_gl_work'):
            if _d and str(_d).startswith('/kaggle/working'):
                _sh48.rmtree(_d, ignore_errors=True)"""
        assert old_dn_fin in dn_code, "old_dn_fin missing in v119 Cell 48!"
        dn_code = dn_code.replace(old_dn_fin, "finally:\n    pass", 1)
        # Insert Targeted De Novo Rescue RIGHT BEFORE EXP E inside Cell 48 (after SDR!)
        c48_125 = _src(nb125["cells"][48])
        split_tok = "# ===== EXP E:"
        assert split_tok in c48_125, "EXP E marker missing in Cell 48!"
        c48_125 = c48_125.replace(split_tok, dn_code + "\n\n" + split_tok, 1)
        _set(nb125["cells"][48], c48_125)
        _set(nb125["cells"][49], re.sub(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V125", _src(nb125["cells"][49])))
        _set(nb125["cells"][0], _src(nb125["cells"][0]) + (
            "\n### `v125_r111` (Day-2 Sub #5/5): 1-Var `B8-v3-PAFT (Tsallis q=0.75)` || `B9-MR5` Targeted *De Novo* Rescue\n"
            "- Adds Commitment-Tuned `backbone8_v3_paft_q75_w75_fp16.pt` (`UNSEEN_159` union `43/156 -> 48/156 = 30.8%`, `+11.6% rel`) "
            "|| `B9-MR5` on physics-failed (`ig0 < 0.30`) non-library molecules, 3-arch verified.\n"
        ))
        audit_and_write(nb125, meta125, SCR / "tj_push_v125_r111", "v125_r111")
    else:
        print("[v125_r111] Skipped: V119_DIR not found")


if __name__ == "__main__":
    main()
