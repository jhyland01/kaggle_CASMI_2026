#!/usr/bin/env python3
"""Builder for Day-2 Sub #5 / Day-3 Option-A Spotless Super-Upgrade (`v126_super` & optional `+STRAT` `v127_strat`).

Takes ANY proven Day-2 live LB winner (`jh_push_v121_r111` .. `jh_push_v124_r111`), keeps `ds=22` unchanged
(ZERO modification to `casmi26-opta-day2`!), mounts private Kaggle Model
`johnnyhyland/casmi-2026-day2-sub5-assets/PyTorch/v1/1`, and cleanly layers ALL THREE zero-leakage breakthroughs:
  1. `raw_mono` Strictly-Monotone Continuous Cell-46 Base-Score Engine (`cell47_rawmono_helper.py`, `0.00s` GPU):
       `[0.50, 0.50, 0.35, 0.25]` (`+0.0152` post-FC41 `10W/1L`, `+0.0245` pre-FC41 `11W/2L`, `+0.0544` TRUE `NEG-ONLY`).
  2. `C2MS-v5-Soup (40/60 q65+q100)` (`c2ms_v5_optA_soup4060_fp16.pt`, `31.96 MB`, `0.00s` extra GPU):
       beats `C2MS-v4` on ALL 3 benchmarks (`POS +0.0096 / NEG +0.0076 / expA +0.0019`).
  3. `NEG-ONLY` Orthogonal Inverse-Transformer Synergy (`DreamsFP-D2-OptA-NEG` 100% `train.parquet`-ONLY Commitment
     Soup via `dreams_neg_helper.py`, `< 2.0s` Kaggle GPU on `ICE=0, GL=0` molecules, `[1.00 C2 + 0.80 DreamsFP]`).
  4. Optional `--enable-strat` (Day-3 1-var ablation): `STRAT` on `weak` (`lib_max < 0.825`, `pos_only`,
     crediting `omerfarukmerey 0.524` & `ishankarnick`), using existing `work/submission_pre_corrob.csv`.

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import ast
import base64
import builtins
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1", "casmi26-v94-fpnet-v2", "dreamsfp_d2_np_ext",
)

OLD_V121_C47_BLOCK = """            # OUR 100% MIT 4-Channel Dual-Polarity Commitment-Tuned C2MS-v4 + Unanimous-3-Arch [0.75, 0.75, 0.50] + POS+NEG +0.35 + NEG-ONLY 0.80 + Chasm Veto!
            _c2_pos_out, _c2_neg_out, _c2_out = {}, {}, {}
            _FW['c2ms'] = dict(status='not_run')
            try:
                _h47_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper.py')], key=lambda p: len(str(p)))
                _lm_hits = sorted([p for p in Path('/kaggle/input').rglob('lm/c2ms_v3_physics.py')], key=lambda p: len(str(p)))
                _c2p_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_v4_optA_q65_fp16.pt')], key=lambda p: len(str(p)))
                _c2n_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_v4_optA_q65_fp16.pt')], key=lambda p: len(str(p)))
                assert _h47_hits and _lm_hits and _c2p_hits and _c2n_hits, f'Missing C2MS-v4 helper/assets: h47={len(_h47_hits)}, lm={len(_lm_hits)}, c2p={len(_c2p_hits)}, c2n={len(_c2n_hits)}'
                for _sp in (str(_h47_hits[0].parent), str(_lm_hits[0].parent.parent)):
                    if _sp not in _sys.path:
                        _sys.path.insert(0, _sp)
                import c2ms_cell47_helper as _h47
                _c2_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                _c2_pos_out, _c2_neg_out, _c2_aud = _h47.score_dual_polarity_c2ms(
                    _test_hits[0], _cands_by_mid, _c2p_hits[0], _c2n_hits[0], device=_c2_dev, batch_size=128
                )
                for _ms in set(_c2_pos_out) | set(_c2_neg_out):
                    _m = {}
                    _m.update(_c2_neg_out.get(_ms, {}))
                    _m.update(_c2_pos_out.get(_ms, {}))
                    if _m:
                        _c2_out[_ms] = _m
                _FW['c2ms'] = _c2_aud
                print(f"[icegl2-c2ms4] {json.dumps(_c2_aud)}", flush=True)
            except Exception as _ec2:
                _FW['c2ms'] = dict(status=f'err: {type(_ec2).__name__}: {str(_ec2)[:180]}', pos_mols=0, neg_mols=0)
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-c2ms4] fallback in rerun: {_ec2}", flush=True)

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

NEW_V126_C47_BLOCK = """            # OUR 100% MIT v126 SUPER CELL 47: `C2MS-v5-Soup (40/60)` + `raw_mono` Continuous Cell-46 Base (`[0.50, 0.50, 0.35, 0.25]`)
            # + `NEG-ONLY` Orthogonal Inverse-Transformer (`DreamsFP-D2-OptA-NEG`, 100% `train.parquet`-ONLY, `[1.00 C2 + 0.80 DreamsFP]`) + Chasm Veto!
            _c2_pos_out, _c2_neg_out, _c2_out = {}, {}, {}
            _FW['c2ms'] = dict(status='not_run')
            try:
                _h47_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper_v5.py')], key=lambda p: len(str(p)))
                _lm_hits = sorted([p for p in Path('/kaggle/input').rglob('lm/c2ms_v3_physics.py')], key=lambda p: len(str(p)))
                _c2p_hits = sorted([p for p in Path('/kaggle/input').rglob('c2ms_v5_optA_soup4060_fp16.pt')], key=lambda p: len(str(p)))
                assert _h47_hits and _lm_hits and _c2p_hits, f'Missing v126 C2MS-v5 assets: h47={len(_h47_hits)}, lm={len(_lm_hits)}, c2p={len(_c2p_hits)}'
                for _sp in (str(_h47_hits[0].parent), str(_lm_hits[0].parent.parent)):
                    if _sp not in _sys.path:
                        _sys.path.insert(0, _sp)
                import c2ms_cell47_helper_v5 as _h47
                _c2_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                _c2_pos_out, _c2_neg_out, _c2_aud = _h47.score_dual_polarity_c2ms(
                    _test_hits[0], _cands_by_mid, _c2p_hits[0], _c2p_hits[0], device=_c2_dev, batch_size=128
                )
                for _ms in set(_c2_pos_out) | set(_c2_neg_out):
                    _m = {}
                    _m.update(_c2_neg_out.get(_ms, {}))
                    _m.update(_c2_pos_out.get(_ms, {}))
                    if _m:
                        _c2_out[_ms] = _m
                _FW['c2ms'] = _c2_aud
                print(f"[icegl2-c2ms5] {json.dumps(_c2_aud)}", flush=True)
            except Exception as _ec2:
                _FW['c2ms'] = dict(status=f'err: {type(_ec2).__name__}: {str(_ec2)[:180]}', pos_mols=0, neg_mols=0)
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-c2ms5] fallback in rerun: {_ec2}", flush=True)

            # 1) `raw_mono` Strictly-Monotone Continuous Cell-46 Base-Score Engine (0.3s CPU, 0.00s GPU!)
            _rm_base_scores = None
            _FW['raw_mono'] = dict(status='not_run')
            try:
                _rm_hits = sorted([p for p in Path('/kaggle/input').rglob('cell47_rawmono_helper.py')], key=lambda p: len(str(p)))
                assert _rm_hits, 'Missing cell47_rawmono_helper.py'
                if str(_rm_hits[0].parent) not in _sys.path:
                    _sys.path.insert(0, str(_rm_hits[0].parent))
                import cell47_rawmono_helper as _rm47
                _rm_base_scores, _rm_aud = _rm47.compute_cell46_raw_mono_scores(
                    Path('/kaggle/working'), Path(_test_hits[0]).parent, _sub_df, assets=Path('/kaggle/input'), scale=1.35
                )
                _FW['raw_mono'] = _rm_aud
                print(f"[icegl2-rawmono] {json.dumps(_rm_aud)}", flush=True)
            except Exception as _erm:
                _FW['raw_mono'] = dict(status=f'err: {type(_erm).__name__}: {str(_erm)[:160]}')
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-rawmono] fallback in rerun: {_erm}", flush=True)

            # 2) `NEG-ONLY` (`ICE=0, GL=0`) Orthogonal Inverse-Transformer (`DreamsFP-D2-OptA-NEG`, `< 2s` GPU, 100% `train.parquet`-ONLY!)
            _dr_neg_out = {}
            _FW['dreams_neg'] = dict(status='not_run')
            try:
                def _dr_vcnt(_d):
                    return sum(1 for _v in (_d.values() if isinstance(_d, dict) else ()) if _v is not None and math.isfinite(float(_v)))
                _neg_only_targets = {
                    str(_m) for _m in _cands_by_mid
                    if _dr_vcnt(_ice_out.get(str(_m))) < 2
                    and _dr_vcnt(_gl_out.get(str(_m))) < 2
                    and _dr_vcnt(_c2_neg_out.get(str(_m))) >= 2
                }
                if _neg_only_targets:
                    _drh_hits = sorted([p for p in Path('/kaggle/input').rglob('dreams_neg_helper.py')], key=lambda p: len(str(p)))
                    _drb_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2.pt')], key=lambda p: len(str(p)))
                    _drd_hits = sorted([p for p in Path('/kaggle/input').rglob('dreamsfp_d2_optA_neg_champ_delta.pt')], key=lambda p: len(str(p)))
                    _fpb_hits = sorted([p for p in Path('/kaggle/input').rglob('casmi26-v2-pool/fp_bits.npy')], key=lambda p: len(str(p)))
                    _r2v_hits = sorted([p for p in Path('/kaggle/input').rglob('v83_pool_fusion.py')], key=lambda p: len(str(p)))
                    assert _drh_hits and _drb_hits and _drd_hits and _fpb_hits and _r2v_hits, (
                        f'Missing DreamsFP-NEG assets: drh={len(_drh_hits)} drb={len(_drb_hits)} '
                        f'drd={len(_drd_hits)} fpb={len(_fpb_hits)} r2v={len(_r2v_hits)}'
                    )
                    if str(_drh_hits[0].parent) not in _sys.path:
                        _sys.path.insert(0, str(_drh_hits[0].parent))
                    import dreams_neg_helper as _drn47
                    _r2_root = _r2v_hits[0].parent.parent if _r2v_hits[0].parent.name == 'route2' else _r2v_hits[0].parent
                    _dr_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                    _dr_neg_out, _dr_aud = _drn47.score_neg_only_with_dreams_d2(
                        test_parquet=Path(_test_hits[0]),
                        cands_by_mid=_cands_by_mid,
                        target_mids=_neg_only_targets,
                        dreams_base_pt=_drb_hits[0],
                        fp_bits_path=_fpb_hits[0],
                        dreams_delta_pt=_drd_hits[0],
                        delta_alpha=1.0,
                        dreams_code_dir=_drb_hits[0].parent,
                        route2_root=_r2_root,
                        device=_dr_dev,
                        batch_size=32,
                    )
                    _FW['dreams_neg'] = _dr_aud
                    print(f"[icegl2-dreams-neg] {json.dumps(_dr_aud)}", flush=True)
                else:
                    _FW['dreams_neg'] = dict(status='no_neg_only_mols', target_mids=0, scored_mols=0)
            except Exception as _edr:
                _FW['dreams_neg'] = dict(status=f'err: {type(_edr).__name__}: {str(_edr)[:180]}')
                if not globals().get('IS_RERUN'):
                    raise
                print(f"[icegl2-dreams-neg] fallback in rerun: {_edr}", flush=True)

            _h47_hits2 = sorted([p for p in Path('/kaggle/input').rglob('c2ms_cell47_helper_v5.py')], key=lambda p: len(str(p)))
            if _h47_hits2 and str(_h47_hits2[0].parent) not in _sys.path:
                _sys.path.insert(0, str(_h47_hits2[0].parent))
            import c2ms_cell47_helper_v5 as _h47_rr
            _new_preds, _st47 = _h47_rr.apply_4ch_unified_rerank(
                _sub_df, _all_cands_by_mid, _seps_by_mid, _formulas_by_mid,
                _ice_out, _gl_out, _c2_pos_out, _c2_neg_out,
                _lib_max_fw, _ext_prot_fw, _gl_fuse,
                w_ice=0.50, w_gl=0.50, w_c2_pos=0.35, w_c2_neg_with_pos=0.25,
                w_c2_neg_only=1.00, w_dreams_neg_only=0.80,
                prot_lib_tau=0.80, fuse_keep1=False,
                base_scores_by_mid=_rm_base_scores,
                dreams_neg_out=_dr_neg_out,
            )
            _n_reranked, _n_r1_moved = _st47['reranked'], _st47['r1_isomer_swaps']
            _FW['fusion_4ch'] = _st47"""

STRAT_BLOCK = """
# ===== Optional Day-3 1-Var Ablation: STRAT on `weak` (`lib_max < 0.825`, `pos_only`) =====
# Credit: omerfarukmerey (0.524) & ishankarnick board probes; 100% Option-A compliant via `submission_pre_corrob.csv`.
import json as _j_st, os as _os_st, time as _t_st
import pandas as _pd_st
from pathlib import Path as _P_st
_V127_STRAT_AUDIT = {'status': 'not_run'}
try:
    _st_t0 = _t_st.time()
    _st_work = _P_st(str(globals().get('ROOT', '/kaggle/working')))
    _st_sub_p = _st_work / 'submission.csv'
    _st_pre_p = _st_work / 'submission_pre_corrob.csv'
    _st_ev_p = _st_work / 'frozen_candidate_evidence.parquet'
    _st_test_hits = sorted([p for p in _P_st('/kaggle/input').rglob('test.parquet')], key=lambda p: len(str(p)))
    assert _st_sub_p.is_file() and _st_pre_p.is_file() and _st_ev_p.is_file() and _st_test_hits, 'STRAT missing files'
    _st_sub = _pd_st.read_csv(_st_sub_p, dtype=str, keep_default_na=False)
    _st_col = 'smiles' if 'smiles' in _st_sub.columns else 'predicted_smiles'
    _st_pre_df = _pd_st.read_csv(_st_pre_p, dtype=str, keep_default_na=False)
    _st_pre_col = 'smiles' if 'smiles' in _st_pre_df.columns else 'predicted_smiles'
    _st_pre = dict(zip(_st_pre_df['molecule_id'].astype(str), _st_pre_df[_st_pre_col]))
    _st_lm = _pd_st.read_parquet(_st_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    _st_te = _pd_st.read_parquet(_st_test_hits[0], columns=['molecule_id', 'ionization_mode'])
    _st_pos_only = _st_te.assign(p=_st_te['ionization_mode'].astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    _st_ext_prot = globals().get('_ext_prot_fw') or set()
    _st_new, _st_weak, _st_chg, _st_r1 = [], 0, 0, 0
    for _m_raw, _cur in zip(_st_sub['molecule_id'], _st_sub[_st_col]):
        _m = str(_m_raw)
        _is_weak = (float(_st_lm.get(_m, 0.0)) < 0.825) and bool(_st_pos_only.get(_m, False)) and (_m not in _st_ext_prot)
        if _is_weak:
            _st_weak += 1
            _old = _st_pre.get(_m, '')
            _lst = [t for t in _old.split(';') if t][:25]
            _val = ';'.join(_lst) if _lst else _cur
        else:
            _val = _cur
        _st_chg += int(_val != _cur)
        _st_r1 += int(_val.split(';')[0] != _cur.split(';')[0])
        _st_new.append(_val)
    _st_res = _st_sub.assign(**{_st_col: _st_new})
    assert len(_st_res) == len(_st_sub) and (_st_res['molecule_id'] == _st_sub['molecule_id']).all()
    _st_sub.to_csv(_st_work / 'submission_pre_strat.csv', index=False)
    _st_tmp = _st_sub_p.with_suffix('.strat_tmp.csv')
    _st_res.to_csv(_st_tmp, index=False)
    _os_st.replace(_st_tmp, _st_sub_p)
    _V127_STRAT_AUDIT = dict(status='applied', weak=_st_weak, changed=_st_chg, r1_changed=_st_r1, seconds=round(_t_st.time() - _st_t0, 2))
    print('[v127-strat]', _j_st.dumps(_V127_STRAT_AUDIT), flush=True)
except Exception as _est:
    _V127_STRAT_AUDIT = dict(status=f'err:{type(_est).__name__}:{str(_est)[:160]}')
    if not globals().get('IS_RERUN'):
        raise
    print('[v127-strat] fallback in rerun:', _est, flush=True)
"""


def audit_notebook(nb_path: Path, meta_path: Path):
    txt = nb_path.read_text(encoding="utf-8")
    meta_txt = meta_path.read_text(encoding="utf-8")
    sz = nb_path.stat().st_size
    assert sz < 1_048_576, f"Notebook {nb_path} exceeds 1 MB: {sz:,} B"
    nb = json.loads(txt)
    meta = json.loads(meta_txt)
    assert len(meta.get("dataset_sources", [])) <= 22, f"ds > 22: {len(meta.get('dataset_sources', []))}"
    assert "gpu" in meta.get("keywords", []), f"Missing keywords=['gpu'] in {meta_path}"
    # Check kernel-metadata.json strictly against BANNED_TOKENS + code cells against active data-source tokens
    meta_hits = [tok for tok in BANNED_TOKENS if tok in meta_txt.lower()]
    assert not meta_hits, f"BANNED TOKENS IN METADATA {meta_path}: {meta_hits}"
    code_banned = ("nakhun/casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1", "casmi26-v94-fpnet-v2", "dreamsfp_d2_np_ext")
    assert "ENABLE_EXTLIB2 = False" in "".join(nb["cells"][2].get("source", [])), "ENABLE_EXTLIB2 must be False!"
    for ci, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            c_low = "".join(cell.get("source", [])).lower()
            ch = [tok for tok in code_banned if tok in c_low]
            assert not ch, f"BANNED CODE TOKEN in cell {ci}: {ch}"

    # Static syntax + undefined-name audit across tail cells (44..end)
    known = set(dir(builtins)) | {
        "SHOW", "IS_RERUN", "ROOT", "COMP", "NB_T0", "PIPELINE_DONE", "COMMIT_MODE",
        "_FW", "_FW_SITE", "_ice_pkg", "_gl_pkg", "_ice_out", "_gl_out", "_c2_out",
        "_lib_max_fw", "_ext_prot_fw", "_sub_df", "_all_cands_by_mid", "_seps_by_mid",
        "_formulas_by_mid", "_cands_by_mid", "_test_hits", "_gl_fuse", "_sys",
        "Path", "torch", "json", "os", "re", "time", "math", "pd", "np",
    }
    for ci, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        tree = ast.parse(src, filename=f"cell_{ci}")
        # Collect all assigned/imported names in earlier cells
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                known.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    known.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    known.add(a.asname or a.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                known.add(node.id)
            elif isinstance(node, ast.arg):
                known.add(node.arg)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                known.add(node.name)
        if ci >= 44:
            undef = sorted({
                node.id for node in ast.walk(tree)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in known
            })
            assert not undef, f"Cell {ci} has potentially undefined names: {undef}"
    print(
        f"[AUDIT OK] {nb_path.name} | size={sz/1024:.1f} KB | ds={len(meta['dataset_sources'])} "
        f"| ms={meta.get('model_sources', [])} | banned=0 | AST=0_undef",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True, help="Directory containing proven Day-2 winner ipynb + kernel-metadata.json")
    ap.add_argument("--out-dir", required=True, help="Output push directory")
    ap.add_argument("--model-source", default="johnnyhyland/casmi-2026-day2-sub5-assets/PyTorch/v1/1")
    ap.add_argument("--audit-tag", default="FINAL-AUDIT-V126-SUPER")
    ap.add_argument("--enable-seq-fc41", action="store_true", help="Also upgrade Stage-1 FROZEN FC41 sequentially to GL-v4-Soup + ICE-v2")
    ap.add_argument("--enable-strat", action="store_true", help="Also append 1-var STRAT cell post-Cell-48")
    ap.add_argument("--slug", default="", help="Optional override kernel slug (without owner prefix)")
    ap.add_argument("--title", default="", help="Optional override kernel title")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)

    nb_path = next(out_dir.glob("*.ipynb"))
    meta_path = out_dir / "kernel-metadata.json"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if args.slug:
        owner = meta["id"].split("/")[0]
        meta["id"] = f"{owner}/{args.slug}"
        new_nb_path = out_dir / f"{args.slug}.ipynb"
        if new_nb_path != nb_path:
            nb_path.rename(new_nb_path)
            nb_path = new_nb_path
        meta["code_file"] = nb_path.name
        if args.title:
            meta["title"] = args.title
        meta["is_private"] = True

    # Add private Kaggle Model source (keeps ds=22 unchanged!)
    ms = list(meta.get("model_sources", []))
    if args.model_source not in ms:
        ms.append(args.model_source)
    meta["model_sources"] = ms
    meta["keywords"] = ["gpu"]

    # Optional 100% SEQUENTIAL Stage-1 FROZEN FC41 symlink-only upgrade (GL-v4-Soup + ICE-v2)
    if args.enable_seq_fc41:
        from route2.build_day2_r111_ladder import OLD_FC41_RUN, make_seq_fc41_run

        s11 = "".join(nb["cells"][11]["source"])
        lines11 = s11.splitlines()
        fi = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_B64 = "))
        si = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_SHA256 = "))
        ns11 = {}
        exec(lines11[fi], ns11)
        fnb = json.loads(base64.b64decode(ns11["FROZEN_B64"]).decode("utf-8"))
        fc41 = "".join(fnb["cells"][41]["source"])
        if OLD_FC41_RUN in fc41:
            fc41_new = fc41.replace(OLD_FC41_RUN, make_seq_fc41_run("glacier_optA_v4_soup_w85.pt", "inten_optA_v2.pt"), 1)
            compile(fc41_new, "v127_frozen_fc41_seq", "exec")
            fnb["cells"][41]["source"] = fc41_new.splitlines(keepends=True)
            new_b = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
            lines11[fi] = f"FROZEN_B64 = {repr(base64.b64encode(new_b).decode('ascii'))}"
            lines11[si] = f"FROZEN_SHA256 = {repr(hashlib.sha256(new_b).hexdigest())}"
            nb["cells"][11]["source"] = ["\n".join(lines11) + "\n"]

    # Patch Cell 47: swap C2MS-v4 -> C2MS-v5-Soup + raw_mono + NEG-ONLY DreamsFP-D2-OptA-NEG
    c47 = "".join(nb["cells"][47]["source"])
    if OLD_V121_C47_BLOCK in c47:
        c47 = c47.replace(OLD_V121_C47_BLOCK, NEW_V126_C47_BLOCK, 1)
        c47 = c47.replace(
            "assert _FW.get('c2ms', {}).get('pos_ckpt') == 'c2ms_v4_optA_q65_fp16.pt'",
            "assert _FW.get('c2ms', {}).get('pos_ckpt') == 'c2ms_v5_optA_soup4060_fp16.pt' and _FW.get('raw_mono', {}).get('status') == 'ok' and _FW.get('fusion_4ch', {}).get('raw_mono_used', 0) > 0 and _FW.get('dreams_neg', {}).get('status') == 'ok' and _FW.get('dreams_neg', {}).get('scored_mols', 0) >= 1",
            1,
        )
    else:
        assert "c2ms_v5_optA_soup4060_fp16.pt" in c47, "Cell 47 missing both v121 and v126 blocks!"
    nb["cells"][47]["source"] = [c47]

    # If EXP E (Cell 48) is present in the chosen base rung, upgrade its C2MS ckpt to C2MS-v5-Soup too!
    c48 = "".join(nb["cells"][48]["source"])
    if "c2ms_v4_optA_q65_fp16.pt" in c48:
        c48 = c48.replace("c2ms_v4_optA_q65_fp16.pt", "c2ms_v5_optA_soup4060_fp16.pt")
    if args.enable_strat and "_V127_STRAT_AUDIT" not in c48:
        c48 = c48 + "\n" + STRAT_BLOCK
    nb["cells"][48]["source"] = [c48]

    # Update FINAL-AUDIT tag in Cell 49
    c49 = "".join(nb["cells"][49]["source"])
    import re as _re
    c49 = _re.sub(r"FINAL-AUDIT-V[A-Z0-9_-]+", args.audit_tag, c49)
    nb["cells"][49]["source"] = [c49]

    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    audit_notebook(nb_path, meta_path)


if __name__ == "__main__":
    main()
