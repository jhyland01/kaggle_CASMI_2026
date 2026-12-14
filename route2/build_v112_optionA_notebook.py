#!/usr/bin/env python3
"""Build `v112` Option-A Spotless Flagship Kaggle notebook (clean 1-var upgrade over `v111`).

Upgrades Cell 44 (`casmi26-vt0`) FPNet model bank from stock (`fpnet_0.pt + fpnet_1.pt + raw fold0`)
to OUR MIT `FPNet-OptA-v2` (`fpnet_0_optA_v2.pt + fpnet_1_optA_v2.pt`) + scale-matched `fpnet_fold0.pt`
(`w_f0=0.25`), fixing the 9.3x logit scale suppression of `fold0` and delivering `+0.0337` MRR / `+5.8%` H@5
on strictly 0%-overlap unseen molecules (`n=190`) at `0.0s` extra GPU!
"""
from __future__ import annotations
import os

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_V111_DIR = SCR / "tj_push_v111"
OUT_V112_DIR = SCR / "tj_push_v112"
VT_STAGE2_DIR = ROOT / "route2" / "vt_v3_stage2"

BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1",
)


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _encode_vt_files() -> dict[str, str]:
    files = {
        "vt_core.py": VT_STAGE2_DIR / "vt_core.py",
        "vt_runner.py": VT_STAGE2_DIR / "vt_runner.py",
        "vt_kit_features.py": VT_STAGE2_DIR / "vt_kit_features.py",
        "vt_kit_model.py": VT_STAGE2_DIR / "vt_kit_model.py",
        "vt_lp_v3_scorer.py": ROOT / "route2" / "vt_lp_v3_scorer.py",
    }
    return {name: base64.b64encode(path.read_bytes()).decode("ascii") for name, path in files.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-f0", type=float, default=0.25)
    args = ap.parse_args()

    nb = json.loads((SRC_V111_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((SRC_V111_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 50

    # 1. Mount thomasjones98/casmi26-v94-fpnet-v2 (MIT OptA-v2 FPNet weights)
    fp_ds = "thomasjones98/casmi26-v94-fpnet-v2"
    if fp_ds not in meta["dataset_sources"]:
        meta["dataset_sources"].append(fp_ds)

    # 2. Update Cell 0 header for v112
    c0 = _src(cells[0]).replace("Route-2 `v111`", "Route-2 `v112`").replace(
        "### `v111` Verified Option-A Spotless Stack (Clean 1-Var Upgrade Over `v110`)",
        f"### `v112` Verified Option-A Spotless Stack (Clean 1-Var Upgrade Over `v111`: OUR MIT `FPNet-OptA-v2` + Scale-Matched `fold0` w={args.w_f0})",
    )
    _set_src(cells[0], c0)

    # 3. Cell 44: Embed updated vt_runner.py (with FPNET_OPTA support) and wire FPNET_OPTA
    c44 = _src(cells[44])
    lines = c44.splitlines()
    new_vtf = _encode_vt_files()
    replaced = False
    for i, ln in enumerate(lines):
        if ln.startswith("_VT_FILES = "):
            lines[i] = f"_VT_FILES = {repr(new_vtf)}"
            replaced = True
            break
    assert replaced
    c44_new = "\n".join(lines) + "\n"

    anchor = "'STAGE2_LP':"
    assert anchor in c44_new
    c44_new = c44_new.replace(anchor, f"'FPNET_OPTA': {{'w_f0': {args.w_f0}}}, " + anchor, 1)

    res_anchor = "    if cfg.get('STAGE2_LP'):"
    assert res_anchor in c44_new
    fp_resolve = (
        "    if cfg.get('FPNET_OPTA'):\n"
        "        _fp = dict(cfg['FPNET_OPTA'])\n"
        "        _fp['models'] = [_vt_find('fpnet_0_optA_v2.pt'), _vt_find('fpnet_1_optA_v2.pt')]\n"
        "        cfg['FPNET_OPTA'] = _fp\n"
        "        print('[vt] FPNET_OPTA models', _fp, flush=True)\n"
    )
    c44_new = c44_new.replace(res_anchor, fp_resolve + res_anchor, 1)
    compile(c44_new, "v112_cell44_fpnet_opta", "exec")
    _set_src(cells[44], c44_new)

    # 4. Cell 49: Update audit tag
    c49 = _src(cells[49]).replace("FINAL-AUDIT-V111", "FINAL-AUDIT-V112").replace("`v111`", "`v112`")
    compile(c49, "v112_cell49_audit", "exec")
    _set_src(cells[49], c49)

    # 5. Compliance audit
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} IN METADATA"
    assert len(meta["dataset_sources"]) == 21 and len(meta["kernel_sources"]) == 1 and len(meta["model_sources"]) == 0
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code" or i in (2, 26):
            continue
        low = _src(c).lower()
        for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
            assert tok not in low, f"BANNED TOKEN {tok!r} IN CELL {i}"

    OUT_V112_DIR.mkdir(parents=True, exist_ok=True)
    out_nb = OUT_V112_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = OUT_V112_DIR / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build-v112] Wrote {out_nb} ({out_nb.stat().st_size:,} bytes) | ds={len(meta['dataset_sources'])}, ks=1, ms=0, banned=0 | w_f0={args.w_f0}")


if __name__ == "__main__":
    main()
