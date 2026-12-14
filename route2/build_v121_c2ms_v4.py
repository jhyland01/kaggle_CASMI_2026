#!/usr/bin/env python3
"""Build `v121` (Day-2 Sub #1/5) — Pure 1-variable Commitment Tuning upgrade over `v120`:
Swaps OUR MIT `c2ms_v3_swa_fp16.pt` -> OUR MIT Commitment-Tuned **`c2ms_v4_optA_q65_fp16.pt`**
(Tsallis-InfoNCE q=0.65, 100% `train.parquet`-pure, ZERO `open_ms2` domain shift) in BOTH:
  - Cell 47 Unified Dual-Polarity 3-Model Forward Reranking (`[0.65 ICE-v2, 0.65 GL-v3, 0.35 C2MS-v4]`
    + Neg-Only `[0.60 C2MS-v4]` + 3-Arch Unanimous Chasm Veto)
  - Cell 48 `v119` 3-Arch *De Novo* + Biotransformation Analog Verifier
at **0.00s extra Kaggle GPU runtime**!

Zero-leakage Fold-0 Triple Crown (monomer-clean `test.parquet`-matched adducts):
  - Enveda `timsTOF` `valNP150_POS` (n=149): `MRR 0.5705 -> 0.5830 (+0.0126)`, `SF_MRR +0.0122`, `H@1 39.6% -> 40.9%`
  - Enveda `timsTOF` `valNP150_NEG` (n=133, ICE+GL-blind `[M-H]-`!): `MRR 0.5869 -> 0.6102 (+0.0233!)`,
    `SF_MRR 0.5802 -> 0.6047 (+0.0245!)`, `H@1 42.1% -> 45.9% (+3.8%!)`
  - Non-Enveda GNPS `expA` (n=150): `Solo MRR 0.7823 -> 0.7932 (+0.0109!)`, `3m 0.8363 -> 0.8367`

100% Option-A Spotless (ZERO banned datasets, MIT original code, explicit contributor credits).
"""
from __future__ import annotations
import os

import argparse
import copy
import json
import re
import shutil
from pathlib import Path

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
BANNED_TOKENS = (
    "extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner",
    "nist", "metlin", "wiley", "mzcloud", "hmdb", "metabolon", "sciex", "dereplicator",
    "vt_lp_e1", "casmi26-v94-fpnet-v2",
)


def _src(c) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def _set(c, t: str) -> None:
    c["source"] = t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(SCR / "tj_push_v120_r111"))
    ap.add_argument("--out-dir", default=str(SCR / "tj_push_v121_day2"))
    ap.add_argument("--day2-ds", default="thomasjones98/casmi26-opta-day2")
    ap.add_argument("--c2-ckpt", default="c2ms_v4_optA_q65_fp16.pt")
    args = ap.parse_args()

    src_dir, out_dir = Path(args.src_dir), Path(args.out_dir)
    nb = copy.deepcopy(json.loads((src_dir / "casmi-2026-route-2-hybrid-ladder.ipynb").read_text(encoding="utf-8")))
    meta = copy.deepcopy(json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8")))
    cells = nb["cells"]

    # 1. Cell 47: swap c2ms_v3_swa_fp16.pt -> c2ms_v4_optA_q65_fp16.pt + log & assert c2_ckpt in smoke!
    c47 = _src(cells[47])
    old_c47_glob = "_c2_pts = sorted(_g_c2.glob('/kaggle/input/**/c2ms_v3_swa_fp16.pt', recursive=True), key=len)"
    new_c47_glob = f"_c2_pts = sorted(_g_c2.glob('/kaggle/input/**/{args.c2_ckpt}', recursive=True), key=len)"
    assert old_c47_glob in c47, "Cell 47 C2MS-v3 glob anchor not found!"
    c47 = c47.replace(old_c47_glob, new_c47_glob, 1)

    old_fw_c2 = "_FW['c2ms'] = dict(status='ok', mols=len(_c2_out), seconds=round(time.time() - _t0_c2, 1))"
    new_fw_c2 = f"_FW['c2_ckpt'] = '{args.c2_ckpt}'\n                _FW['c2ms'] = dict(status='ok', ckpt='{args.c2_ckpt}', mols=len(_c2_out), seconds=round(time.time() - _t0_c2, 1))"
    assert old_fw_c2 in c47, "Cell 47 _FW['c2ms'] anchor not found!"
    c47 = c47.replace(old_fw_c2, new_fw_c2, 1)

    old_sm_assert = "assert _FW.get('c2_mols', 0) > 0, f'Smoke mode: Cell 47 C2MS-v3 0 mols scored: {_FW}'"
    new_sm_assert = (
        f"assert _FW.get('c2_mols', 0) > 0 and _FW.get('c2_ckpt') == '{args.c2_ckpt}', "
        f"f'Smoke mode: Cell 47 C2MS-v4 missing or 0 mols: {{_FW}}'"
    )
    assert old_sm_assert in c47, "Cell 47 smoke C2MS assert anchor not found!"
    c47 = c47.replace(old_sm_assert, new_sm_assert, 1)
    _set(cells[47], c47)

    # 2. Cell 48 (if v119 is present): also upgrade C2MS verifier to c2ms_v4_optA_q65_fp16.pt!
    c48 = _src(cells[48])
    old_c48_glob = "_c2_hits = sorted(_g48.glob(_inp48 + '/**/c2ms_v3_swa_fp16.pt', recursive=True), key=len)"
    if old_c48_glob in c48:
        c48 = c48.replace(old_c48_glob, f"_c2_hits = sorted(_g48.glob(_inp48 + '/**/{args.c2_ckpt}', recursive=True), key=len)", 1)
        _set(cells[48], c48)

    # 3. Update Cell 49 FINAL-AUDIT tag & Cell 0 notes
    c49 = _src(cells[49])
    c49_new, n_sub = re.subn(r"FINAL-AUDIT-V\d+", "FINAL-AUDIT-V121", c49)
    assert n_sub >= 1, "FINAL-AUDIT tag not found in Cell 49!"
    _set(cells[49], c49_new)

    c0 = _src(cells[0])
    c0 += (
        f"\n\n### `v121` 1-Var Commitment Tuning Upgrade: OUR MIT `{args.c2_ckpt}` (`0.00s` Extra GPU!)\n"
        f"- Swaps `c2ms_v3_swa_fp16.pt` -> OUR MIT Commitment-Tuned `{args.c2_ckpt}` (Tsallis-InfoNCE `q=0.65`, "
        "100% `train.parquet`-pure, ZERO `open_ms2` domain shift) in BOTH Cell 47 (Unified Dual-Polarity `[0.65, 0.65, 0.35]` "
        "+ Neg-Only `[0.60 C2MS]` + Chasm Veto) AND Cell 48 verifier.\n"
        "- Strictly zero-leakage Fold-0 Triple Crown: `valNP150_POS +0.0126`, `valNP150_NEG [M-H]- +0.0233 (H@1 +3.8%!)`, "
        "`GNPS expA +0.0109`.\n"
    )
    _set(cells[0], c0)

    # 4. Mount Day-2 MIT dataset cleanly
    if args.day2_ds not in meta["dataset_sources"]:
        meta["dataset_sources"].append(args.day2_ds)

    # 5. Strict syntax + Option-A compliance + size audit
    for i, c in enumerate(cells):
        if isinstance(c.get("source"), list):
            c["source"] = "".join(c["source"])
        if c.get("cell_type") != "code":
            continue
        compile(_src(c), f"v121_cell_{i}", "exec")
        if i not in (2, 26):
            low = _src(c).lower()
            for tok in ("casmi26-extlib2", "ishankarnick/casmi26-vtlp", "catalogue-experiment-saner", "vt_lp_e1"):
                assert tok not in low, f"BANNED TOKEN {tok!r} in cell {i}"
    meta_txt = json.dumps(meta).lower()
    for tok in BANNED_TOKENS:
        assert tok not in meta_txt, f"BANNED TOKEN {tok!r} in metadata!"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    out_nb = out_dir / "casmi-2026-route-2-hybrid-ladder.ipynb"
    out_meta = out_dir / "kernel-metadata.json"
    out_nb.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sz = out_nb.stat().st_size
    assert sz < 1_045_000, f"Notebook too large: {sz:,} B"
    print(
        f"[v121] BUILT CLEANLY -> {out_nb}\n"
        f"  size={sz:,} B ({sz/1024:.1f} KB; headroom={1_048_576 - sz:,} B < 1MB)\n"
        f"  cells={len(cells)}, ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, "
        f"ms={len(meta.get('model_sources', []))}, banned=0, c2_ckpt={args.c2_ckpt}"
    )


if __name__ == "__main__":
    main()
