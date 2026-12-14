#!/usr/bin/env python3
"""Build `v100` Option-A Spotless Flagship — clean 1-variable additive jump on top of verified `v99`!

Exact 1-variable delta vs `v99`:
  - Inserts **OUR 100% MIT Targeted Dark-Matter *De Novo* Rescue** (`route2/v99_denovo_pre_icegl.py` —
    `B8-v2 WiSE-50` + `B9 Multi-Root SWA` trained 100% on competition `train.parquet`, Tri-Modal
    verified via Stock FPNet + DreamsFP-D2-OptA + C2MS-v3, strictly Rank-1 locked!) right AFTER
    Cell 46 (`Corrob` + Stage B Congeners) and RIGHT BEFORE Cell 47 (`Protected, Prioritized
    Full-Coverage Post-VT Stock ICE+GL`)!
  - Because it runs right before `Cell 47`, every Dark-Matter molecule rescued by our *de novo*
    engine automatically enters Tier-1 priority for `ICEBERG 2.1 + GLACIER` forward-MS/MS verification!
  - Mounts `thomasjones98/casmi-2026-route1-backbones/PyTorch/v1/1` + `thomasjones98/casmi26-v93-assets`
    (ZERO banned datasets, ZERO glob collisions with `FROZEN_B64`!).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V99_DIR = SCR / "tj_push_v99"
OUT_V100_DIR = SCR / "tj_push_v100"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


CELL_V100_DENOVO_PRE_ICEGL = """# ===== Cell v100-DeNovo: OUR 100% MIT Targeted Dark-Matter De Novo Rescue (B8-v2 + B9-MR5) BEFORE Post-VT ICE+GL =====
# Targets ONLY the ~280 hardest unsolved Class-3 Dark-Matter molecules (library_max < 0.80, not ext_protected,
# no strong v97 congener >= 0.50, lowest Rank-1 FPNet+DreamsFP confidence).
# Decodes novel mass-matched (<= 12 ppm) structures via our 0.240 pure-de-novo LB backbones (trained 100% on
# competition train.parquet), verifies via Tri-Modal (FPNet + DreamsFP-D2-OptA + C2MS-v3) with HARD Rank-1 lock,
# and feeds modified molecules directly into Cell 47 Full-Coverage Post-VT ICE+GL Tier-1 priority!
import glob as _g100, json as _j100, os as _os100, subprocess as _sp100, sys as _sys100, time as _t100, traceback as _tb100
from pathlib import Path as _P100

_dn100_t0 = _t100.time()
_dn100_work = _P100(str(globals().get('ROOT', '/kaggle/working')))
_dn100_is_rerun = bool(globals().get('IS_RERUN', False))
_dn100_nb_t0 = float(globals().get('NB_T0', _dn100_t0))
_dn100_audit = {'version': 'v100-denovo-pre-icegl-1.0', 'status': 'skipped', 'is_rerun': _dn100_is_rerun}

try:
    _elapsed_h = (_t100.time() - _dn100_nb_t0) / 3600.0
    if _dn100_is_rerun and _elapsed_h >= 7.15:
        _dn100_audit['status'] = f'skipped_session_guard ({_elapsed_h:.2f}h)'
    else:
        _inp = '/kaggle/input'
        _scr_hits = sorted(_g100.glob(_inp + '/**/v99_denovo_pre_icegl.py', recursive=True), key=len)
        _v93_hits = sorted(_g100.glob(_inp + '/**/v93_dark_matter_denovo.py', recursive=True), key=len)
        _c2_hits = sorted(_g100.glob(_inp + '/**/c2ms_v3_swa_fp16.pt', recursive=True), key=len)
        _b8_hits = sorted(_g100.glob(_inp + '/**/backbone8_v2_wise50_fp16.pt', recursive=True) + _g100.glob(_inp + '/**/*backbone8*wise*.pt', recursive=True), key=len)
        _b9_hits = sorted(_g100.glob(_inp + '/**/backbone9_multiroot_swa_late_fp16.pt', recursive=True) + _g100.glob(_inp + '/**/*backbone9*swa*.pt', recursive=True), key=len)
        _fb_hits = sorted(_g100.glob(_inp + '/**/casmi26-v2-pool/fp_bits.npy', recursive=True) + _g100.glob(_inp + '/**/fp_bits.npy', recursive=True), key=len)
        _te_hits = sorted([p for p in _g100.glob(_inp + '/**/test.parquet', recursive=True) if 'sample_submission' not in p], key=len)
        assert _scr_hits and _v93_hits and _c2_hits and _b8_hits and _b9_hits and _fb_hits and _te_hits, (
            f'missing v100 de novo assets: scr={bool(_scr_hits)} v93={bool(_v93_hits)} c2={bool(_c2_hits)} '
            f'b8={bool(_b8_hits)} b9={bool(_b9_hits)} fb={bool(_fb_hits)} te={bool(_te_hits)}'
        )
        _v93_root = str(_P100(_v93_hits[0]).resolve().parent.parent)
        _c2_root = str(_P100(_c2_hits[0]).resolve().parent)
        _cfg_p = _dn100_work / 'v100_denovo_cfg.json'
        _out_a = _dn100_work / 'v100_denovo_audit.json'
        _budget = min(1200.0, max(120.0, (7.35 - _elapsed_h) * 3600.0)) if _dn100_is_rerun else 180.0
        _cfg = dict(
            work=str(_dn100_work),
            sub_csv=str(_dn100_work / 'submission.csv'),
            is_rerun=_dn100_is_rerun,
            budget_s=float(_budget),
            max_mols=280 if _dn100_is_rerun else 3,
            v93_root=_v93_root,
            c2_root=_c2_root,
            b8_pt=_b8_hits[0],
            b9_pt=_b9_hits[0],
            c2_pt=_c2_hits[0],
            fp_bits=_fb_hits[0],
            test_pq=_te_hits[0],
            fp_npz=str(_dn100_work / 'vt_fpnet_logits.npz'),
            dr_npz=str(_dn100_work / 'dreams_optA_logits.npz'),
            out_audit=str(_out_a),
        )
        _cfg_p.write_text(_j100.dumps(_cfg, indent=1), encoding='utf-8')
        _p = _sp100.run([_sys100.executable, _scr_hits[0], str(_cfg_p)], timeout=int(_budget + 300), check=False)
        assert _p.returncode == 0 and _out_a.is_file(), f'v100 de novo subprocess failed rc={_p.returncode}'
        _dn100_audit = _j100.loads(_out_a.read_text(encoding='utf-8'))
except Exception as _e100:
    _tb100.print_exc()
    _dn100_audit.update(status='failed_closed_kept_parent', error=repr(_e100), elapsed_s=round(_t100.time() - _dn100_t0, 1))
    if not _dn100_is_rerun:
        raise
print('[v100-denovo-driver]', _j100.dumps(_dn100_audit), flush=True)
"""


def main():
    nb = json.loads((SRC_V99_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50, f"Expected 50 cells from v99, got {len(cells)}"

    c0 = _src(cells[0]).replace("Route-2 `v99`", "Route-2 `v100`")
    if "Targeted Dark-Matter De Novo Rescue" not in c0:
        c0 += (
            "\n\n### `v100` Single-Variable Upgrade over `v99` (100% Option-A Spotless & MIT)\n"
            "- **Pre-ICE+GL Targeted Dark-Matter *De Novo* Rescue (`v99_denovo_pre_icegl.py`)**: runs our 0.240 pure-*de-novo* "
            "LB backbones (`B8-v2 WiSE-50` + `B9 Multi-Root SWA`, trained strictly on competition `train.parquet`) on the ~280 "
            "lowest-confidence unsolved Class-3 Dark-Matter molecules, verified by Tri-Modal (`Stock FPNet + DreamsFP-D2-OptA + "
            "C2MS-v3`) with hard Rank-1 lock right before `Protected Full-Coverage Post-VT ICE+GL`!\n"
        )
    _set_src(cells[0], c0)

    # Insert new cell right BEFORE Cell 47 (`ICEGL_GL_POLICY`)!
    assert "ICEGL_GL_POLICY" in _src(cells[47])
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CELL_V100_DENOVO_PRE_ICEGL.splitlines(keepends=True),
    }
    cells.insert(47, new_cell)
    # Now old Cell 49 is at index 50!
    _set_src(cells[50], _src(cells[50]).replace("[FINAL-AUDIT-V99]", "[FINAL-AUDIT-V100]"))

    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"v100_cell_{idx:02d}", "exec")
            n_code += 1

    if OUT_V100_DIR.exists():
        shutil.rmtree(OUT_V100_DIR)
    OUT_V100_DIR.mkdir(parents=True)
    out_nb = OUT_V100_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = json.loads((SRC_V99_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "thomasjones98/casmi26-v93-assets" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("thomasjones98/casmi26-v93-assets")
    if "thomasjones98/casmi-2026-route1-backbones/PyTorch/v1/1" not in meta.get("model_sources", []):
        meta.setdefault("model_sources", []).append("thomasjones98/casmi-2026-route1-backbones/PyTorch/v1/1")
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            for bt in BANNED_TOKENS:
                assert bt not in s.lower(), f"BANNED TOKEN {bt} in {k}: {s}"
    (OUT_V100_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT v100 CLEANLY: {out_nb}\n"
        f"  cells={len(cells)}, code_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
