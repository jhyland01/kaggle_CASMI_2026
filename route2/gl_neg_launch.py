#!/usr/bin/env python3
"""100% MIT Negative-Mode Launcher for GLACIER (`GLACIER-OptA-NEG`, [M-H]- / [M+CHO2]- / [M+Cl]-).

Drop-in subprocess wrapper around `casmi26-glacier/gl_runner.py` (exact same CLI, wheels, site dir,
chunking, entropy_sim scoring, time budget, and atomic JSON output), enabling negative-mode monomer
adducts natively supported by `ms_pred.glacier.JointModel`'s `(14, 22)` `adduct_embedder`.

Usage:
    python gl_neg_launch.py <gl_pkg_dir> <in.json> <out.json> --ckpt <glacier_optA_neg.pt> \
        [--device cuda:1] [--budget 1800] [--site /kaggle/working/ice_site] [--any-rdkit]
"""
from __future__ import annotations

import importlib.util
import os
import sys

sys.dont_write_bytecode = True

NEG_ADDUCT_MAP = {
    "[M-H]-": "[M-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H-CO2]-": "[M-H-CO2]-",
}
NEG_COV = tuple(sorted(set(NEG_ADDUCT_MAP.values())))


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("Usage: gl_neg_launch.py <gl_pkg_dir> <in.json> <out.json> [--ckpt ...]")
    pkg_dir = os.path.abspath(sys.argv[1])
    runner_py = os.path.join(pkg_dir, "gl_runner.py")
    if not os.path.isfile(runner_py):
        raise FileNotFoundError(f"gl_runner.py not found in {pkg_dir}")

    spec = importlib.util.spec_from_file_location("gl_runner_neg", runner_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    mod.COV = NEG_COV

    def _is_covered_neg(sp):
        md = sp.get("mode")
        neg = (md == -1) or (isinstance(md, str) and md.lower() in ("negative", "neg", "-", "-1"))
        if not neg:
            return False
        ad = NEG_ADDUCT_MAP.get(str(sp.get("adduct", "")))
        if ad is None:
            return False
        sp["adduct"] = ad
        return True

    mod.is_covered = _is_covered_neg
    return int(mod.main())


if __name__ == "__main__":
    sys.exit(main())
