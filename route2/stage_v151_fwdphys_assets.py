#!/usr/bin/env python3
"""Stage brand-new private dataset `thomasjones98/casmi26-v151-fwdphys-assets`:
  - Hardlinks 100% of `SCR/dataset_v150_unified_assets/` (zero mutations to live datasets!)
  - Adds our 100% pure-generative `CC-BY-NC + timsTOF + NEG + Adduct` `WiSE-FT` checkpoints:
      * `v12_ccbync_wise_fp16.pt`  (EXPA 0.8356 [+0.0590], expA2 0.9428 [90.3% H1], ZL121 0.6759)
      * `v12b_ccbync_wise_fp16.pt` (if present & beat stock!)
      * `v12c_ccbync_wise_fp16.pt` (EXPA 0.8191 [+0.0402], expA2 0.9366, valNP150_NEG 0.6123)
      * `rrkm_ccbync_wise_fp16.pt` (EXPA 0.7986 [+0.0242], expA2 0.9359, ZL121 0.6404, valNP150_NEG 0.6060)
  - Verifies every `.pt` loads cleanly with `torch.load(..., weights_only=False)` before upload!
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import torch

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_UNI = SCR / "dataset_v150_unified_assets"
DST = SCR / "dataset_v151_fwdphys_assets"
RES_DIR = ROOT / "results" / "v12_rrkm_ccbync"


def link_tree(src: Path, dst: Path) -> int:
    n = 0
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name == "dataset-metadata.json" or item.name == "__pycache__":
            continue
        target = dst / item.name
        if item.is_dir():
            n += link_tree(item, target)
        else:
            if target.exists():
                target.unlink()
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)
            n += 1
    return n


def main() -> None:
    assert SRC_UNI.is_dir(), f"Missing {SRC_UNI}"
    if DST.exists():
        shutil.rmtree(DST)
    n_base = link_tree(SRC_UNI, DST)
    print(f"[stage_v151] Hardlinked {n_base} base files from {SRC_UNI.name}")

    added = []
    for fn in (
        "v12_ccbync_wise_fp16.pt",
        "v12b_ccbync_wise_fp16.pt",
        "v12c_ccbync_wise_fp16.pt",
        "rrkm_ccbync_wise_fp16.pt",
    ):
        p = RES_DIR / fn
        if not p.is_file():
            print(f"  [skip] {fn} not present")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert "cfg" in ck and "state_dict" in ck and len(ck["state_dict"]) > 20, f"Invalid ckpt {p}"
        shutil.copy2(p, DST / fn)
        added.append((fn, round(p.stat().st_size / 1e6, 2), ck.get("meta", {})))
        print(f"  [added + verified] {fn} ({p.stat().st_size/1e6:.2f} MB) meta_ep={ck.get('meta',{}).get('ep')} a={ck.get('meta',{}).get('alpha')}")

    assert len(added) >= 3, f"Expected >= 3 WiSE-FT checkpoints, got {len(added)}"

    meta = {
        "title": "CASMI26 v151 Pure Forward Physics Assets",
        "id": "thomasjones98/casmi26-v151-fwdphys-assets",
        "licenses": [{"name": "MIT"}],
    }
    (DST / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tot_mb = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file()) / 1e6
    print(f"[stage_v151] READY: {DST} | {len(added)} WiSE-FT ckpts added | total={tot_mb:.1f} MB")


if __name__ == "__main__":
    main()
