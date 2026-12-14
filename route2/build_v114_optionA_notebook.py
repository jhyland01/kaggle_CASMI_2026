#!/usr/bin/env python3
"""Build `v114` Option-A Spotless Flagship Kaggle notebook (1-var upgrade: fixed `neg-wf-c2ms`).

Fixes the Ver 29 lookup bug (`**/lm/c2ms_v3_physics.py` instead of `c2ms_v3_swa_fp16.pt.parent`)
and attaches our strictly negative-mode-only (`ICE+GL`-blind) within-formula `C2MS-v3` forward
MS/MS physics reranker (`+0.0131` MRR / `+0.0110` CASMI / `3/3` folds up on `UNSEEN_159`).
"""
from __future__ import annotations
import os

import argparse
import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_DEFAULT = SCR / "tj_push_v113"
OUT_V114_DIR = SCR / "tj_push_v114"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(SRC_DEFAULT))
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Import CELL49_NEGC2MS_AND_AUDIT from build_v109_negmode_c2ms.py and apply the 1-line lm/ lookup fix!
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_v109_negmode_c2ms as b109

    c_neg = b109.CELL49_NEGC2MS_AND_AUDIT
    old_root_block = (
        "        _code_root = str(_P49(_c2_pts[0]).resolve().parent)\n"
        "        if _code_root not in _sys49.path:\n"
        "            _sys49.path.insert(0, _code_root)\n"
    )
    new_root_block = (
        "        _lm_hits = sorted(_g49.glob(_inp + '/**/lm/c2ms_v3_physics.py', recursive=True), key=len)\n"
        "        assert _lm_hits, 'casmi26-v91-c2ms-code (lm/c2ms_v3_physics.py) not mounted!'\n"
        "        _code_root = str(_P49(_lm_hits[0]).resolve().parent.parent)\n"
        "        if _code_root not in _sys49.path:\n"
        "            _sys49.path.insert(0, _code_root)\n"
    )
    assert old_root_block in c_neg, "Anchor missing in CELL49_NEGC2MS_AND_AUDIT"
    c_neg = c_neg.replace(old_root_block, new_root_block, 1)
    old_sp_dict = (
        "                _c2_specs[_ms].append({\n"
        "                    'precursor_mz': float(_r.precursor_mz),\n"
        "                    'adduct': _add,\n"
        "                    'ionization_mode': _pol,\n"
        "                    'collision_energy_ev': float(_ce_a.mean()) if len(_ce_a) else 30.0,\n"
        "                    'ms2_mzs': _np49.asarray(_r.ms2_mzs, dtype=_np49.float64),\n"
        "                    'ms2_normalized_intensities': _np49.asarray(_r.ms2_normalized_intensities, dtype=_np49.float64),\n"
        "                })"
    )
    new_sp_dict = (
        "                _c2_specs[_ms].append({\n"
        "                    'prec': float(_r.precursor_mz),\n"
        "                    'adduct': _add,\n"
        "                    'ion_mode': 1.0 if _pol.startswith('pos') else -1.0,\n"
        "                    'ce_resolved': float(_ce_a.mean()) if len(_ce_a) else 30.0,\n"
        "                    'mz': _np49.asarray(_r.ms2_mzs, dtype=_np49.float64),\n"
        "                    'it': _np49.asarray(_r.ms2_normalized_intensities, dtype=_np49.float64),\n"
        "                })"
    )
    assert old_sp_dict in c_neg, "Missing _c2_specs dict anchor"
    c_neg = c_neg.replace(old_sp_dict, new_sp_dict, 1)
    old_call = "score_pools_with_c2ms_v3(_c2_pools, _c2_specs, _c2_bundle, device=_dev49)"
    new_call = "score_pools_with_c2ms_v3(_c2_bundle, _c2_pools, _c2_specs, device=_dev49)"
    assert old_call in c_neg, "Missing score_pools_with_c2ms_v3 call anchor"
    c_neg = c_neg.replace(old_call, new_call, 1)
    c_neg = c_neg.replace("v109-neg-wf-c2ms-1.0", "v114-neg-wf-c2ms-1.1").replace("FINAL-AUDIT-V109", "FINAL-AUDIT-V114")
    compile(c_neg, "v114_cell_negc2ms", "exec")

    # Replace final audit cell with combined neg-wf-c2ms + final audit cell
    _set_src(cells[-1], c_neg)

    # Update Cell 0 header
    c0 = _src(cells[0]).replace("Route-2 `v113`", "Route-2 `v114`").replace("Route-2 `v112`", "Route-2 `v114`")
    c0 += (
        "\n\n### `v114` Single-Variable Addition: Negative-Mode-Only Within-Formula `C2MS-v3` Forward Physics\n"
        "- Runs our MIT `c2ms_v3_swa_fp16.pt` strictly within same-formula isomer groups (`lam=0.60`, `lib_max>=0.80` / ExtLib Rank-1 locked) "
        "exclusively on negative-mode-only molecules where both ICEBERG and GLACIER are blind (`+0.0131` MRR on `UNSEEN_159`, `3/3` folds up).\n"
    )
    _set_src(cells[0], c0)

    # Mount thomasjones98/casmi26-v91-c2ms-code
    c2_ds = "thomasjones98/casmi26-v91-c2ms-code"
    if c2_ds not in meta["dataset_sources"]:
        meta["dataset_sources"].append(c2_ds)

    # Compliance audit
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} IN METADATA"
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code" or i in (2, 26):
            continue
        low = _src(c).lower()
        for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
            assert tok not in low, f"BANNED TOKEN {tok!r} IN CELL {i}"

    if OUT_V114_DIR.exists():
        shutil.rmtree(OUT_V114_DIR)
    OUT_V114_DIR.mkdir(parents=True)
    out_nb = OUT_V114_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = OUT_V114_DIR / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build-v114] Wrote {out_nb} ({out_nb.stat().st_size:,} bytes, {len(cells)} cells) | ds={len(meta['dataset_sources'])}, ks=1, ms=0, banned=0")


if __name__ == "__main__":
    main()
