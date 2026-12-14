#!/usr/bin/env python3
"""Build 1-variable additive v97 Option-A Spotless Kaggle notebook directly on top of verified v96 (Version 18).

Exact 1-variable delta vs v96:
  1. Cell 44 (`vt0`): adds 4-line `vt_fpnet_logits.npz` save inside `vt_runner.py` (ZERO change to vt0 outputs, 0s extra GPU!).
  2. Cell 45: upgrades `v96-vt-congener` (D-L1 raw modcos, 38.9% recall) -> `v97-congener` (100% MIT 76-SMARTS
     multi-source `train.parquet` + spotless `extlib-gnps-full` + Full-2,997-`nplib` 3-Seed Bagged Scale-Invariant
     JSON GBDT Ranker; 64.4% recall, unseen lock AUC=0.9567; Stage A `VT x Congener + AGREE_TOWER` + Stage B
     Rank-1-locked Class-3 Dark-Matter insertion `slots=(2,4,6), pred >= 0.0`).
  3. Cell 0 credits & Cell 49 audit tag updated.
  4. ALL other cells (1-43, 46-48) are 100% BYTE-FOR-BYTE IDENTICAL to audited v96 (Version 18)!
"""
from __future__ import annotations
import os

import ast
import base64
import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V96_DIR = SCR / "tj_push_v96"
OUT_V97_DIR = SCR / "tj_push_v97"

BANNED_TOKENS = (
    "extlib2", "casmi26-vtlp", "casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def patch_cell44_dump_fpnet_logits(src: str) -> str:
    """Add 4-line `vt_fpnet_logits.npz` save inside embedded `vt_runner.py` (0s extra GPU, zero behavioral change to vt0!)."""
    tree = ast.parse(src)
    old_vt_files = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_VT_FILES":
                    old_vt_files = ast.literal_eval(node.value)
                    break
    assert old_vt_files and "vt_runner.py" in old_vt_files, "_VT_FILES missing in Cell 44"

    vr_old = base64.b64decode(old_vt_files["vt_runner.py"]).decode("utf-8")
    anchor = "    print(f'logits for {len(tasks)} molecules ({_dr_blended} blended w/ DreamsFP-D2-OptA) {time.time()-T0:.0f}s on {dev}', flush=True)"
    assert anchor in vr_old, "vt_runner.py logits print anchor not found"
    dump_block = (
        anchor
        + "\n    if tasks:\n"
        + "        np.savez_compressed(os.path.join(os.path.dirname(OUT), 'vt_fpnet_logits.npz'), "
        + "mids=np.array([str(_t[0]) for _t in tasks]), Z=np.stack([_t[2].astype(np.float16) for _t in tasks]))\n"
        + "        print(f'[vt] saved vt_fpnet_logits.npz for {len(tasks)} mols', flush=True)"
    )
    vr_new = vr_old.replace(anchor, dump_block, 1)
    compile(vr_new, "vt_runner_v97.py", "exec")

    old_b64 = old_vt_files["vt_runner.py"]
    new_b64 = base64.b64encode(vr_new.encode("utf-8")).decode("ascii")
    assert old_b64 in src, "old vt_runner.py b64 literal not found in Cell 44 source"
    new_src = src.replace(old_b64, new_b64, 1)
    compile(new_src, "v97_cell44_vt0", "exec")
    return new_src


CELL45_V97_CONGENER = """# ===== Cell v97: OUR 100% MIT Multi-Source 76-SMARTS Congener Engine + Full-2997 Bagged GBDT Ranker =====
# Inspired by mass-shifted spectral analog discovery & VT x Analog Agreement (josepedrosolano / casmi26-v66ag).
# Original MIT implementation (`v97_congener_engine.py`, `v97_congener_overlay.py`, `v97_congener_ranker.json`):
#   - Dual-source spotless index (`train.parquet` + Option-A `extlib-gnps-full` excl. GNPS-NIH-*, >343k [M+H]+ scaffolds)
#   - 76-SMARTS NP biotransformations (64.4% exact GT recall on 250 unseen Enveda NPs, self-excluded)
#   - 0s extra GPU: reuses `vt_fpnet_logits.npz` (Cell 44) + `dreams_optA_logits.npz` (Cell 14) with unit-RMS scale invariance
#   - Stage A: `VT x Congener Agreement + AGREE_TOWER` (`w=0.65`, `min_pred=-1.0`, exact `vt_core.merge`)
#   - Stage B: Rank-1-locked Class-3 Dark-Matter Insertion (`slots=(2,4,6)`, `pred >= 0.0`, 0.0000 In-Pool regression)
import glob as _g_v97, sys as _sys_v97, traceback as _tb_v97
from pathlib import Path as _P_v97
try:
    _ov_hits = sorted(_g_v97.glob('/kaggle/input/**/v97_congener_overlay.py', recursive=True), key=len)
    assert _ov_hits, 'v97_congener_overlay.py not found in /kaggle/input (casmi26-v96-overlays v2)'
    _ov_dir = str(_P_v97(_ov_hits[0]).parent)
    if _ov_dir not in _sys_v97.path:
        _sys_v97.path.insert(0, _ov_dir)
    import v97_congener_overlay as _v97_co
    _V97_CONGENER_AUDIT = _v97_co.run_v97_congener_overlay(
        work=_P_v97(str(globals().get('ROOT', '/kaggle/working'))),
        comp=_P_v97(str(globals().get('COMP', '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))),
        vt_rule=globals().get('VT_RULE', {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}),
        is_rerun=bool(globals().get('IS_RERUN', False)),
        agree_w=0.65,
        agree_min_pred=-1.0,
        agree_tower=True,
        insert_slots=(2, 4, 6),
        insert_min_pred=0.0,
        direct_lib_tau=0.80,
        nb_t0=globals().get('NB_T0', None),
        max_session_hours=7.4,
    )
except Exception as _e_v97:
    _tb_v97.print_exc()
    if not bool(globals().get('IS_RERUN', False)):
        raise
    print(f'[v97-congener] fallback in rerun, submission preserved: {_e_v97}', flush=True)
"""


def main():
    nb = json.loads((SRC_V96_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50, f"Expected 50 cells from v96, got {len(cells)}"

    # Update Cell 0 Markdown header cleanly (crediting josepedrosolano & documenting exact 1-variable v97 delta)
    c0 = _src(cells[0])
    c0 = c0.replace("Route-2 `v96`", "Route-2 `v97`")
    c0 = c0.replace("v96", "v97")
    if "v97_congener_ranker.json" not in c0:
        c0 += (
            "\n\n### `v97` Single-Variable Upgrade over `v96` (100% Option-A Spotless & MIT)\n"
            "- **Cell 44 (`vt0`)**: Saves `vt_fpnet_logits.npz` (4 lines, 0s extra GPU, byte-identical `vt0` behavior).\n"
            "- **Cell 45 (`v97-congener`)**: Replaces `D-L1`-only raw `modcos` congener agreement (`38.9%` recall) with "
            "our 100% MIT Multi-Source (`train.parquet` + spotless `extlib-gnps-full` excl. `GNPS-NIH-*`, `343k` `[M+H]+` scaffolds) "
            "76-SMARTS Biosynthetic Congener Engine (`64.4%` exact-GT recall on 250 unseen Enveda NPs) + Full-`2,997`-`nplib` "
            "3-Seed Bagged Scale-Invariant JSON GBDT Ranker (`v97_congener_ranker.json`, unseen `lock AUC = 0.9567`), combining "
            "`VT x Congener + AGREE_TOWER` (`w=0.65`) and Rank-1-locked Class-3 Dark-Matter Insertion (`slots=(2,4,6), pred>=0.0`). "
            "Inspired by `josepedrosolano`'s mass-shifted analog & `VT x Analog Agreement` (`casmi26-v66ag`).\n"
        )
    _set_src(cells[0], c0)

    # Patch Cell 44 (4-line vt_fpnet_logits.npz dump) & Cell 45 (v97-congener)
    assert "VIRTUAL NATURAL-PRODUCT TIER" in _src(cells[44])
    assert "v96-vt-congener" in _src(cells[45])
    _set_src(cells[44], patch_cell44_dump_fpnet_logits(_src(cells[44])))
    _set_src(cells[45], CELL45_V97_CONGENER)

    # Update final audit tag in Cell 49
    c49 = _src(cells[49]).replace("[FINAL-AUDIT-V96]", "[FINAL-AUDIT-V97]")
    _set_src(cells[49], c49)

    # Compile-check EVERY SINGLE CODE CELL!
    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"v97_cell_{idx:02d}", "exec")
            n_code += 1

    # Stage tj_push_v97 cleanly
    if OUT_V97_DIR.exists():
        shutil.rmtree(OUT_V97_DIR)
    OUT_V97_DIR.mkdir(parents=True)
    out_nb = OUT_V97_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Copy exact verified kernel-metadata.json from v96 (ds=19, ks=1, ms=0, 0 banned!)
    meta = json.loads((SRC_V96_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            sl = s.lower()
            for bt in BANNED_TOKENS:
                assert bt not in sl, f"BANNED TOKEN {bt} in {k}: {s}"
    (OUT_V97_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT v97 CLEANLY: {out_nb}\n"
        f"  cells={len(cells)}, code_cells_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
