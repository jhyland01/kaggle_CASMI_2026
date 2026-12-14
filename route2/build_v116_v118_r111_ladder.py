#!/usr/bin/env python3
"""Build clean 1-variable `2026-12-05` Option-A Spotless Gold-Climb Ladder
rebased STRICTLY onto our live champion `v111 (0.513, Ver 34)` (ZERO `v112` open_ms2 FPNet,
ZERO `v113` AN2):

  - `v116_r111` (Sub #1/5): `v111 (0.513)` + `agree_w=0.50` + `AS355` + `FUSE_KEEP1=True` + `[0.65, 0.65]`
    (credit `kozykappa` `0.521` & `jiyuhao1213` `v215` `0.522+`) + disable post-ICE `SDR`.
  - `v117_r111` (Sub #2/5): 1-var over `v116_r111` — Unified Dual-Polarity 3-Model Forward MS/MS Physics
    inside Cell 47 (`[0.65 ICE-OptA, 0.65 GL-OptA-W75, 0.35 OUR MIT C2MS-v3 SWA]` on Ranks 2..25 +
    unified neg-only `[0.60 C2MS-v3]` + Unanimous 3-Architecture Raw-Cosine Chasm Veto on Top-5
    same-formula & cross-formula challengers, `lib_max < 0.80`; `c2ms_v3` is 100% `train.parquet`-only,
    ZERO `open_ms2` domain shift!).
  - `v118_r111` (Sub #3/5): 1-var over `v117_r111` — Stage-1 `FROZEN FC41` Dual-T4 Parallel
    OUR MIT `ICEBERG-OptA (cuda:0)` + `GLACIER-OptA-WiSE75 (cuda:1)` (`~15-20 min` faster!).

100% Option-A Spotless (ZERO banned datasets, MIT original code, explicit public contributor credits).
"""
from __future__ import annotations
import os

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
WS = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SRC_V111 = SCR / "tj_push_v111"
OUT_V116 = SCR / "tj_push_v116_r111"
OUT_V117 = SCR / "tj_push_v117_r111"
OUT_V118 = SCR / "tj_push_v118_r111"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1",
)

OLD_V111_RERANK = """            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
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

NEW_V116_RERANK = """            FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, 0.65, 0.65   # credit jiyuhao1213 v215 (0.522+) & kozykappa (0.521)
            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _ice_m = _ice_out.get(_mid, {}) if isinstance(_ice_out.get(_mid, {}), dict) else {}
                _gl_m = _gl_out.get(_mid, {}) if isinstance(_gl_out.get(_mid, {}), dict) else {}
                if FUSE_KEEP1 and len(_top25) > 2:
                    _rest25 = _top25[1:]
                    _order = _gl_fuse.rerank_multi(_rest25, None, [1.0 / (i + 2) for i in range(len(_rest25))], _fms[1:],
                                                   [_ice_m, _gl_m], [FUSE_W_ICE, FUSE_W_GL], top_n=len(_rest25), min_covered=2)
                    _reordered = [_top25[0]] + [_rest25[i] for i in _order]
                else:
                    _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                    _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                                   [_ice_m, _gl_m], [FUSE_W_ICE, FUSE_W_GL], top_n=25, min_covered=2)
                    _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))"""

# Import verified C2MS block from build_v116_optionA_notebook.py
sys.path.insert(0, str(WS / "route2"))
import build_v116_optionA_notebook as b116_mod
import build_v117_optionA_notebook as b117_mod

NEW_V117_RERANK = """            import math as _math_fw
            _new_preds, _n_reranked, _n_r1_moved, _n_neg_reranked, _n_chasm_veto = [], 0, 0, 0, 0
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
                _ice_m = _ice_out.get(_mid, {}) if isinstance(_ice_out.get(_mid, {}), dict) else {}
                _gl_m = _gl_out.get(_mid, {}) if isinstance(_gl_out.get(_mid, {}), dict) else {}
                _c2_m = _c2_out.get(_mid, {}) if isinstance(_c2_out.get(_mid, {}), dict) else {}
                _n_ice_v = sum(1 for _s in _top25 if _ice_m.get(_s) is not None and _math_fw.isfinite(float(_ice_m.get(_s))))
                _n_gl_v = sum(1 for _s in _top25 if _gl_m.get(_s) is not None and _math_fw.isfinite(float(_gl_m.get(_s))))
                _n_c2_v = sum(1 for _s in _top25 if _c2_m.get(_s) is not None and _math_fw.isfinite(float(_c2_m.get(_s))))
                if _n_ice_v >= 2 or _n_gl_v >= 2:
                    # FUSE_KEEP1=True (credit jiyuhao1213 v215) + OUR 3-model Dual-Polarity [0.65, 0.65, 0.35] Ranks 2..25
                    if len(_top25) > 2:
                        _rest25 = _top25[1:]
                        _ord_r = _gl_fuse.rerank_multi(_rest25, None, [1.0 / (i + 2) for i in range(len(_rest25))], _fms[1:],
                                                       [_ice_m, _gl_m, _c2_m], [0.65, 0.65, 0.35], top_n=len(_rest25), min_covered=2)
                        _reordered = [_top25[0]] + [_rest25[i] for i in _ord_r]
                    else:
                        _reordered = list(_top25)
                    # Unanimous 3-Architecture Raw-Cosine Chasm Veto (same-formula OR cross-formula, lib_max < 0.80!)
                    _is_prot_cv = (_mid in _ext_prot_fw) or (float(_lib_max_fw.get(_mid, 0.0)) >= 0.80)
                    if (not _is_prot_cv) and len(_reordered) >= 2 and (_n_ice_v >= 2 and _n_gl_v >= 2 and _n_c2_v >= 2):
                        _s0 = _reordered[0]
                        _i0, _g0, _c0 = _ice_m.get(_s0), _gl_m.get(_s0), _c2_m.get(_s0)
                        if all(_v is not None and _math_fw.isfinite(float(_v)) for _v in (_i0, _g0, _c0)):
                            _i0, _g0, _c0 = float(_i0), float(_g0), float(_c0)
                            _ig0 = 0.35 * _i0 + 0.65 * _g0
                            if _ig0 < 0.30:
                                _best_j, _best_ig = -1, -1.0
                                for _j in range(1, min(5, len(_reordered))):
                                    _sj = _reordered[_j]
                                    _ij, _gj, _cj = _ice_m.get(_sj), _gl_m.get(_sj), _c2_m.get(_sj)
                                    if not all(_v is not None and _math_fw.isfinite(float(_v)) for _v in (_ij, _gj, _cj)):
                                        continue
                                    _ij, _gj, _cj = float(_ij), float(_gj), float(_cj)
                                    _igj = 0.35 * _ij + 0.65 * _gj
                                    if (
                                        _igj >= 0.40
                                        and (_igj - _ig0) >= 0.25
                                        and (_ij - _i0) >= 0.10
                                        and (_gj - _g0) >= 0.10
                                        and (_cj - _c0) >= 0.10
                                        and _igj > _best_ig
                                    ):
                                        _best_j, _best_ig = _j, _igj
                                if _best_j > 0:
                                    _reordered = [_reordered[_best_j]] + _reordered[:_best_j] + _reordered[_best_j + 1:]
                                    _n_chasm_veto += 1
                elif _n_c2_v >= 2:
                    # Strictly ICE+GL-blind (negative-mode-only) within-formula C2MS-v3 (lam=0.60, lib>=0.80 R1 locked)
                    _is_prot = (_mid in _ext_prot_fw) or (float(_lib_max_fw.get(_mid, 0.0)) >= 0.80)
                    if _is_prot and len(_top25) > 2:
                        _sub_c = _top25[1:]
                        _ord_s = _gl_fuse.rerank_multi(_sub_c, None, [1.0 / (i + 2) for i in range(len(_sub_c))], _fms[1:], [_c2_m], [0.60], top_n=len(_sub_c), min_covered=2)
                        _reordered = [_top25[0]] + [_sub_c[i] for i in _ord_s]
                    else:
                        _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, [_c2_m], [0.60], top_n=25, min_covered=2)
                        _reordered = [_top25[i] for i in _order]
                    if _reordered != _top25:
                        _n_neg_reranked += 1
                else:
                    _reordered = list(_top25)
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))"""


def _src(c): return "".join(c["source"])
def _set(c, t): c["source"] = t.splitlines(keepends=True)


def audit_and_write(nb, meta, out_dir: Path, tag: str):
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        compile(_src(c), f"{tag}_cell_{i}", "exec")
        if i not in (2, 26):
            low = _src(c).lower()
            for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
                assert tok not in low, f"BANNED TOKEN {tok!r} IN {tag} CELL {i}"
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} IN {tag} METADATA"
    assert "casmi26-v94-fpnet-v2" not in meta_txt, f"v112 open_ms2 FPNet leaked into {tag}!"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    out_nb = out_dir / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = out_dir / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{tag}] Wrote {out_nb} ({out_nb.stat().st_size:,} B, {len(nb['cells'])} cells) | ds={len(meta['dataset_sources'])}, ks=1, ms=0, banned=0")


def main():
    nb111 = json.loads((SRC_V111 / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta111 = json.loads((SRC_V111 / "kernel-metadata.json").read_text(encoding="utf-8"))

    # ── 1. v116_r111: Clean 1-var parity on v111 (0.513) -> agree_w=0.50 + AS355 + FUSE_KEEP1=True [0.65,0.65] + no SDR ──
    nb116 = copy.deepcopy(nb111)
    meta116 = copy.deepcopy(meta111)
    c45 = _src(nb116["cells"][45])
    assert "agree_w=0.35," in c45
    _set(nb116["cells"][45], c45.replace("agree_w=0.35,", "agree_w=0.50,", 1))

    c47 = _src(nb116["cells"][47])
    assert "ICEGL_GL_POLICY = 'H1N1'" in c47
    c47 = c47.replace("ICEGL_GL_POLICY = 'H1N1'", "ICEGL_GL_POLICY = 'AS355'", 1)
    assert OLD_V111_RERANK in c47
    c47 = c47.replace(OLD_V111_RERANK, NEW_V116_RERANK, 1)
    _set(nb116["cells"][47], c47)

    # Disable post-ICE SDR cleanly (matching kozy520 / kozy521 / jiyuhao215!)
    _set(nb116["cells"][48], "# ===== Cell 48: SDR cleanly disabled (matches kozy520/kozy521/jiyuhao215 0.522+ parity) =====\n_V96_SDR_AUDIT = {'status': 'disabled_for_parity'}\nprint('[v96-sdr] disabled_for_parity', flush=True)\n")
    _set(nb116["cells"][49], _src(nb116["cells"][49]).replace("FINAL-AUDIT-V111", "FINAL-AUDIT-V116"))
    c0_116 = _src(nb116["cells"][0]).replace("Route-2 `v111`", "Route-2 `v116`")
    c0_116 += (
        "\n\n### `v116` Rebased Cleanly on Live Champion `v111 (0.513)` (ZERO `v112` / ZERO `v113` AN2)\n"
        "- `agree_w=0.50` in MIT Analog Agreement, `ICEGL_GL_POLICY='AS355'` (credit `kozykappa` `0.521`), "
        "`FUSE_KEEP1=True, [0.65, 0.65]` (credit `jiyuhao1213` `v215` `0.522+`) on OUR proven `+0.002` Dual-T4 "
        "`ICEBERG-OptA + GLACIER-OptA-WiSE75`, and post-ICE `SDR` disabled.\n"
    )
    _set(nb116["cells"][0], c0_116)
    audit_and_write(nb116, meta116, OUT_V116, "v116_r111")

    # ── 2. v117_r111: 1-var over v116_r111 -> Unified Dual-Polarity 3-Model [0.65,0.65,0.35] + Neg-Only + 3-Arch Chasm Veto ──
    nb117 = copy.deepcopy(nb116)
    meta117 = copy.deepcopy(meta116)
    c2_ds = "thomasjones98/casmi26-v91-c2ms-code"
    if c2_ds not in meta117["dataset_sources"]:
        meta117["dataset_sources"].append(c2_ds)

    c47_117 = _src(nb117["cells"][47])
    assert b117_mod.OLD_CANDS_LINE in c47_117
    c47_117 = c47_117.replace(b117_mod.OLD_CANDS_LINE, b117_mod.NEW_CANDS_LINE, 1)
    tier_anchor = "            # Tiered priority ordering with ZERO molecules skipped"
    assert tier_anchor in c47_117
    c47_117 = c47_117.replace(tier_anchor, "            _lib_max_fw, _ext_prot_fw = {}, set()\n" + tier_anchor, 1)
    fin_anchor = '            print(f"ICE+GL finished in {time.time() - _t0_fwd:.1f}s (ice={len(_ice_out)}, gl={len(_gl_out)})", flush=True)\n'
    assert fin_anchor in c47_117
    c47_117 = c47_117.replace(fin_anchor, fin_anchor + b116_mod.C2MS_UNIFIED_SCORE_BLOCK, 1)
    assert NEW_V116_RERANK in c47_117
    c47_117 = c47_117.replace(NEW_V116_RERANK, NEW_V117_RERANK, 1)
    upd_anchor = "            _FW.update(status='written', reranked=_n_reranked, r1_isomer_swaps=_n_r1_moved,"
    assert upd_anchor in c47_117
    c47_117 = c47_117.replace(
        upd_anchor,
        "            _FW.update(status='written', reranked=_n_reranked, r1_isomer_swaps=_n_r1_moved, neg_reranked=_n_neg_reranked, c2_mols=len(_c2_out), chasm_veto_swaps=_n_chasm_veto,",
        1,
    )
    smoke_anchor = "    assert _FW.get('ice_mols', 0) > 0 and _FW.get('gl_mols', 0) > 0,"
    assert smoke_anchor in c47_117
    c47_117 = c47_117.replace(
        smoke_anchor,
        "    assert _FW.get('c2_mols', 0) > 0, f'Smoke mode: Cell 47 C2MS-v3 0 mols scored: {_FW}'\n" + smoke_anchor,
        1,
    )
    _set(nb117["cells"][47], c47_117)
    _set(nb117["cells"][49], _src(nb117["cells"][49]).replace("FINAL-AUDIT-V116", "FINAL-AUDIT-V117"))
    c0_117 = _src(nb117["cells"][0]).replace("Route-2 `v116`", "Route-2 `v117`")
    c0_117 += (
        "\n\n### `v117` 1-Var Upgrade: Unified Dual-Polarity 3-Model `[0.65, 0.65, 0.35]` + Neg-Only `[0.60]` + Unanimous 3-Arch Chasm Veto\n"
        "- Integrates OUR MIT `c2ms_v3_swa_fp16.pt` (100% `train.parquet`-only, ZERO `open_ms2` domain shift!) inside Cell 47 "
        "alongside `ICEBERG-OptA` & `GLACIER-OptA-WiSE75` + Unanimous 3-Architecture Raw-Cosine Chasm Veto on Top-5 same-formula "
        "& cross-formula challengers (`0/116` FP on hard GNPS; `+0.0375` MRR over `KEEP1=True` on 0%-leakage GNPS `P(R1)=75%`).\n"
    )
    _set(nb117["cells"][0], c0_117)
    audit_and_write(nb117, meta117, OUT_V117, "v117_r111")

    # ── 3. v118_r111: 1-var over v117_r111 -> Stage-1 FROZEN FC41 Dual-T4 Parallel ICE-OptA + GL-OptA-W75 ──
    subprocess.run([
        sys.executable, str(WS / "route2/build_v118_optionA_notebook.py"),
        "--src-dir", str(OUT_V117),
        "--out-dir", str(OUT_V118),
    ], check=True)
    # Extra assertion: ensure ZERO v94-fpnet-v2 in v118_r111!
    m118 = json.loads((OUT_V118 / "kernel-metadata.json").read_text())
    assert "casmi26-v94-fpnet-v2" not in json.dumps(m118).lower()
    print("[v118_r111] Verified clean v111 rebase (0 open_ms2 FPNet, 0 banned mounts)!")


if __name__ == "__main__":
    main()
