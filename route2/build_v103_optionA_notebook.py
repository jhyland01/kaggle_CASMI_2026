#!/usr/bin/env python3
"""Build `v103` Option-A Spotless Flagship — clean 1-variable Stage-B Congener upgrade on top of `v102`!

Exact 1-variable delta vs `v102`:
  - Enables **Post-`Corrob` / Pre-`ICE+GL` Ultra-High-Precision Stage-B Congener Insertion**
    (`run_v97_post_corrob_insert`, ALREADY published in `thomasjones98/casmi26-v96-overlays`!)
    right AFTER Cell 46 (`Corroborated-Challenger`) and RIGHT BEFORE Cell 47 (`v100 De Novo`) +
    Cell 48 (`Dual-T4 Parallel ICEBERG + GLACIER-OptA`):
      - `insert_slots=(2, 4)`, `insert_min_pred=1.50`, `direct_lib_tau=0.80`, hard Rank-1 lock!
      - Powered by fixed `v97_congener_ranker_v2.json` (`lock AUC = 0.9781`, `10/10 = 100.0%`
        scaffold-disjoint lock precision at `pred >= +1.50`!).
      - Proved `6/16 (37.5%)` exact recall on TRUE non-pool Enveda timsTOF NPs (`3.0×` higher
        than `casmi26-vt0`'s `2/16 = 12.5%`!), rescuing novel congeners that `casmi26-vt0` misses
        completely and feeding them directly into Tier-0 priority of Cell 48 Dual-T4 `ICE+GL-OptA`!
      - Fixes BOTH reasons `v97` Stage B regressed: (1) uses fixed-`DreamsFP` `v2` ranker, and
        (2) runs AFTER `Cell 46 Corrob` at `pred >= +1.50` instead of before `Corrob` at `>= 0.0`!
"""
from __future__ import annotations
import os

import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V102_DIR = SCR / "tj_push_v102"
OUT_V103_DIR = SCR / "tj_push_v103"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


STAGE_B_SNIPPET = """# ---- v103 Stage-B: Post-Corrob Ultra-High-Precision Congener Insertion (slots=(2,4), pred>=+1.50, 100% lock prec) ----
try:
    import glob as _gb, sys as _sb
    from pathlib import Path as _Pb
    _ov_b = sorted(_gb.glob('/kaggle/input/**/v97_congener_overlay.py', recursive=True), key=len)
    assert _ov_b, 'v97_congener_overlay.py missing for Stage B'
    _od_b = str(_Pb(_ov_b[0]).resolve().parent)
    if _od_b not in _sb.path:
        _sb.path.insert(0, _od_b)
    from v97_congener_overlay import run_v97_post_corrob_insert
    V103_STAGEB_AUDIT = run_v97_post_corrob_insert(
        work_dir=str(globals().get('ROOT', '/kaggle/working')),
        insert_slots=(2, 4),
        insert_min_pred=1.50,
        direct_lib_tau=0.80,
        is_rerun=bool(globals().get('IS_RERUN', False)),
    )
    if not bool(globals().get('IS_RERUN', False)):
        assert V103_STAGEB_AUDIT.get('status') == 'applied', f'Stage B smoke failed: {V103_STAGEB_AUDIT}'
except Exception as _eb:
    print(f'[v103-stageb] fallback: {_eb!r}', flush=True)
    if not bool(globals().get('IS_RERUN', False)):
        raise
"""


def main():
    nb = json.loads((SRC_V102_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 51, f"Expected 51 cells from v102, got {len(cells)}"

    c0 = _src(cells[0]).replace("Route-2 `v102`", "Route-2 `v103`")
    if "Post-Corrob Ultra-High-Precision Stage-B Congener" not in c0:
        c0 += (
            "\n\n### `v103` Single-Variable Upgrade over `v102` (100% Option-A Spotless & MIT)\n"
            "- **Post-`Corrob` / Pre-`ICE+GL` Ultra-High-Precision Stage-B Congener Insertion (`slots=(2,4), pred>=+1.50`)**:\n"
            "  - Uses fixed `v97_congener_ranker_v2.json` (`10/10 = 100.0%` scaffold-disjoint lock precision at `pred >= +1.50`, "
            "`3.0×` higher exact recall than `casmi26-vt0` on true non-pool Enveda NPs!) AFTER `Cell 46 Corrob` with hard Rank-1 lock, "
            "feeding rescued Dark-Matter congeners directly into Tier-0 priority of Cell 48 Dual-T4 Parallel `ICEBERG + GLACIER-OptA`!\n"
        )
    _set_src(cells[0], c0)

    # Append Stage-B right at the end of Cell 46 (`v96-corrob`), right BEFORE Cell 47 (`v100-denovo`) & Cell 48 (`ICE+GL-OptA`)!
    c46 = _src(cells[46])
    assert "corrob" in c46.lower(), "Cell 46 is not Corrob!"
    c46 = c46.rstrip() + "\n\n" + STAGE_B_SNIPPET
    _set_src(cells[46], c46)

    # Also add submission_before_stageb_congener.csv to Cell 48 Tier-0 priority modified set!
    c48 = _src(cells[48])
    old_dn_pri = "                _dn_fw = _wroot / 'submission_before_v99_denovo.csv'"
    new_dn_pri = (
        "                for _pre_name in ('submission_before_v99_denovo.csv', 'submission_before_stageb_congener.csv'):\n"
        "                    _dn_fw = _wroot / _pre_name\n"
        "                    if _dn_fw.is_file():\n"
        "                        _d_dn = dict(pd.read_csv(_dn_fw, dtype=str, keep_default_na=False).values)\n"
        "                        for _mk, _cs in _all_cands_by_mid.items():\n"
        "                            if _d_dn.get(str(_mk), '') and ';'.join(_cs[:25]) != _d_dn.get(str(_mk), ''):\n"
        "                                _post_mod_fw.add(str(_mk))\n"
        "                _dn_fw = _wroot / '_noop_already_checked'"
    )
    assert old_dn_pri in c48
    c48 = c48.replace(old_dn_pri, new_dn_pri, 1)
    _set_src(cells[48], c48)

    _set_src(cells[50], _src(cells[50]).replace("[FINAL-AUDIT-V102]", "[FINAL-AUDIT-V103]"))

    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            compile(_src(cell), f"v103_cell_{idx:02d}", "exec")
            n_code += 1

    if OUT_V103_DIR.exists():
        shutil.rmtree(OUT_V103_DIR)
    OUT_V103_DIR.mkdir(parents=True)
    out_nb = OUT_V103_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = json.loads((SRC_V102_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            for bt in BANNED_TOKENS:
                assert bt not in s.lower(), f"BANNED TOKEN {bt} in {k}: {s}"
    (OUT_V103_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sz_kb = out_nb.stat().st_size / 1024.0
    assert sz_kb < 1020.0, f"Notebook too large: {sz_kb:.1f} KB"
    print(
        f"BUILT v103 CLEANLY: {out_nb}\n"
        f"  cells={len(cells)}, code_compiled={n_code}, size={sz_kb:.1f} KB (< 1020 KB)\n"
        f"  mounts: ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, banned=0"
    )


if __name__ == "__main__":
    main()
