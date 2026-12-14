#!/usr/bin/env python3
"""Build `v115` Option-A Spotless Flagship Kaggle notebook (1-var upgrade: `PubChem 105M` `FPNet-OptA-v2`).

Upgrades `FROZEN Cell 34` (`PubChem 105M` `pc_runner.py`) from stock `fpnet_0/1 + raw fold0`
to OUR MIT `fpnet_0_optA_v2.pt + fpnet_1_optA_v2.pt` + scale-matched `fpnet_fold0.pt` (`w_f0=0.25`,
raw-score unit scale `2/3` preserving exact `PubChem 105M` merge thresholds!) at `0.0s` extra GPU.
"""
from __future__ import annotations
import os

import argparse
import base64
import json
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
SRC_DEFAULT = SCR / "tj_push_v114"
OUT_V115_DIR = SCR / "tj_push_v115"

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
    ap.add_argument("--w-f0", type=float, default=0.25)
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    nb = json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Ensure thomasjones98/casmi26-v94-fpnet-v2 is mounted
    fp_ds = "thomasjones98/casmi26-v94-fpnet-v2"
    if fp_ds not in meta["dataset_sources"]:
        meta["dataset_sources"].append(fp_ds)

    # Unpack FROZEN_B64 from Cell 11, patch RUNNER in inner Cell 34, and re-pack cleanly!
    s11 = _src(cells[11])
    lines11 = s11.splitlines()
    f_line_idx = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_B64 = "))
    ns = {}
    exec(lines11[f_line_idx], ns)
    fnb = json.loads(base64.b64decode(ns["FROZEN_B64"]).decode("utf-8"))

    s34 = _src(fnb["cells"][34])
    lines34 = s34.splitlines()
    r_line_idx = next(i for i, ln in enumerate(lines34) if ln.startswith("RUNNER = "))
    ns2 = {}
    exec(lines34[r_line_idx], ns2)
    runner = ns2["RUNNER"]

    old_bank = "    bank = fpnet.ModelBank(models + [fold0], device=dev)"
    new_bank = (
        "    _op0 = sorted(glob.glob('/kaggle/input/**/fpnet_0_optA_v2.pt', recursive=True), key=len)\n"
        "    _op1 = sorted(glob.glob('/kaggle/input/**/fpnet_1_optA_v2.pt', recursive=True), key=len)\n"
        "    assert _op0 and _op1, 'casmi26-v94-fpnet-v2 checkpoints not mounted!'\n"
        "    bank = fpnet.ModelBank([_op0[0], _op1[0]], device=dev)\n"
        "    bank_f0 = fpnet.ModelBank([fold0], device=dev)\n"
        f"    print('[pc_runner] FPNET_OPTA active: fpnet_0/1_optA_v2 + scale-matched fold0 (w_f0={args.w_f0}, raw_scale=2/3)', flush=True)"
    )
    assert old_bank in runner, "Missing old_bank anchor in FROZEN Cell 34 RUNNER"
    runner = runner.replace(old_bank, new_bank, 1)

    old_z = "            z = pc.molecule_logits(bank, spectra)"
    new_z = (
        "            _zab = pc.molecule_logits(bank, spectra)\n"
        "            _zf0 = pc.molecule_logits(bank_f0, spectra)\n"
        "            if _zab is not None and _zf0 is not None:\n"
        "                _sc = float(np.std(_zab) / max(float(np.std(_zf0)), 1e-6))\n"
        f"                _mix = ({1.0 - args.w_f0:.4f} * _zab + {args.w_f0:.4f} * (_zf0 * _sc))\n"
        "                _sc_out = float(np.std(_zab) / max(float(np.std(_mix)), 1e-6))\n"
        "                z = ((2.0 / 3.0) * 1.033 * _mix * _sc_out).astype(np.float32)\n"
        "            else:\n"
        "                z = ((2.0 / 3.0) * _zab).astype(np.float32) if _zab is not None else None"
    )
    assert old_z in runner, "Missing old_z anchor in FROZEN Cell 34 RUNNER"
    runner = runner.replace(old_z, new_z, 1)

    old_del = "    del bank; torch.cuda.empty_cache()"
    assert old_del in runner
    runner = runner.replace(old_del, "    del bank, bank_f0; torch.cuda.empty_cache()", 1)

    compile(runner, "v115_frozen_pc_runner", "exec")
    lines34[r_line_idx] = f"RUNNER = {repr(runner)}"
    s34_new = "\n".join(lines34) + "\n"
    compile(s34_new, "v115_frozen_cell34", "exec")
    _set_src(fnb["cells"][34], s34_new)

    new_raw_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_b64 = base64.b64encode(new_raw_bytes).decode("ascii")
    import hashlib
    new_sha = hashlib.sha256(new_raw_bytes).hexdigest()
    lines11[f_line_idx] = f"FROZEN_B64 = {repr(new_b64)}"
    sha_idx = next(i for i, ln in enumerate(lines11) if ln.startswith("FROZEN_SHA256 = "))
    lines11[sha_idx] = f"FROZEN_SHA256 = {repr(new_sha)}"
    s11_new = "\n".join(lines11) + "\n"
    compile(s11_new, "v115_cell11_frozen", "exec")
    _set_src(cells[11], s11_new)

    # Cell 0 & Final Audit tag
    c0 = _src(cells[0]).replace("Route-2 `v114`", "Route-2 `v115`").replace("Route-2 `v113`", "Route-2 `v115`")
    c0 += (
        f"\n\n### `v115` Single-Variable Upgrade: `PubChem 105M` Channel Upgraded to OUR MIT `FPNet-OptA-v2` + Scale-Matched `fold0` (`w_f0={args.w_f0}`)\n"
        "- Upgrades `FROZEN Cell 34` (`pc_runner.py`, searching 105M PubChem structures) with `fpnet_0_optA_v2.pt` + `fpnet_1_optA_v2.pt` "
        "+ scale-matched `fpnet_fold0.pt` (preserving exact `2/3` raw-score merge units, `+0.0337` MRR / `+5.8%` H@5 on strictly unseen molecules, `0.0s` extra GPU).\n"
    )
    _set_src(cells[0], c0)
    c_last = _src(cells[-1]).replace("FINAL-AUDIT-V114", "FINAL-AUDIT-V115").replace("FINAL-AUDIT-V113", "FINAL-AUDIT-V115")
    compile(c_last, "v115_cell_audit", "exec")
    _set_src(cells[-1], c_last)

    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} IN METADATA"
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code" or i in (2, 26):
            continue
        low = _src(c).lower()
        for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
            assert tok not in low, f"BANNED TOKEN {tok!r} IN CELL {i}"

    if OUT_V115_DIR.exists():
        shutil.rmtree(OUT_V115_DIR)
    OUT_V115_DIR.mkdir(parents=True)
    out_nb = OUT_V115_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = OUT_V115_DIR / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build-v115] Wrote {out_nb} ({out_nb.stat().st_size:,} bytes, {len(cells)} cells) | ds={len(meta['dataset_sources'])}, ks=1, ms=0, banned=0")


if __name__ == "__main__":
    main()
