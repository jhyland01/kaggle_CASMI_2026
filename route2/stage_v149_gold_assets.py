#!/usr/bin/env python3
"""Stage (and optionally upload) brand-new private Kaggle dataset `thomasjones98/casmi26-v149-gold-assets`.

Consolidates:
  1. All 5 A100 de novo checkpoints + scripts from `SCR/dataset_v147_a100_assets/` (hardlinked — ZERO
     mutation to live `casmi26-v147-a100-assets` or `casmi26-v145-all-assets`!).
  2. 2-Seed `AtomPeak-RegioXL v2` checkpoints (`atompeak_regioxl_v2_cv_best_fp16.pt` +
     `atompeak_regioxl_v2_full_best_fp16.pt`, verified FP32 `sin_inv_max == 1253.6602`!).
  3. All `v149` production Python modules:
     - `atompeak_regioxl_kit.py`
     - `v149_regioxl_kaggle_scorer.py`
     - `v149_cont_s1_meta_fusion.py`
     - `v149_outsider_rescue.py`
     - `denovo_disagreement_court_v149.py`

Keeping everything inside ONE `casmi26-v149-gold-assets` dataset lets `v149` notebooks swap
`casmi26-v147-a100-assets` -> `casmi26-v149-gold-assets` and remain strictly at `ds=24, ks=1, ms=0, tot=25 <= 25`!

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V147_SRC = SCR / "dataset_v147_a100_assets"
REGIOXL_SRC = ROOT / "results/atompeak_regioxl_v2"
OUT_DIR = SCR / "dataset_v149_gold_assets"

V149_PY_FILES = [
    ROOT / "route2/atompeak_regioxl_kit.py",
    ROOT / "route2/v149_regioxl_kaggle_scorer.py",
    ROOT / "route2/v149_cont_s1_meta_fusion.py",
    ROOT / "route2/v149_outsider_rescue.py",
    ROOT / "route2/denovo_disagreement_court_v149.py",
]


def _sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _verify_regioxl_ckpt(p: Path) -> float:
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    inv = sd["mz_sin.inv"].float()
    mx = float(inv.max().item())
    assert abs(mx - 1253.6602) < 0.2, f"Corrupted ExactSinEmb in {p.name}: {mx}"
    assert sd["mz_sin.inv"].dtype == torch.float32, f"Non-FP32 mz_sin.inv in {p.name}: {sd['mz_sin.inv'].dtype}"
    return mx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regioxl_dir", type=str, default=str(REGIOXL_SRC))
    ap.add_argument("--allow_cv_only", action="store_true", help="Allow staging when only cv_best checkpoint exists yet")
    ap.add_argument("--upload", action="store_true", help="Create private Kaggle dataset on TJ account")
    args = ap.parse_args()

    rx_dir = Path(args.regioxl_dir)
    cv_ck = rx_dir / "atompeak_regioxl_v2_cv_best_fp16.pt"
    full_ck = rx_dir / "atompeak_regioxl_v2_full_best_fp16.pt"
    assert cv_ck.is_file(), f"Missing CV checkpoint: {cv_ck}"
    if not args.allow_cv_only:
        assert full_ck.is_file(), f"Missing Full Refit checkpoint: {full_ck} (pass --allow_cv_only to stage CV-only)"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    # 1. Hardlink all files from V147_SRC (except dataset-metadata.json / manifest_v147.json)
    assert V147_SRC.is_dir(), f"Missing {V147_SRC}"
    for p in sorted(V147_SRC.iterdir()):
        if p.name in ("dataset-metadata.json", "manifest_v147.json") or not p.is_file():
            continue
        dst = OUT_DIR / p.name
        os.link(str(p), str(dst))

    # 2. Copy verified AtomPeak-RegioXL v2 checkpoints
    staged_rx = []
    for ck in (cv_ck, full_ck):
        if ck.is_file():
            sin_mx = _verify_regioxl_ckpt(ck)
            dst = OUT_DIR / ck.name
            shutil.copy2(str(ck), str(dst))
            staged_rx.append({"file": ck.name, "mb": round(dst.stat().st_size / 1e6, 2), "sin_inv_max": round(sin_mx, 4), "sha16": _sha16(dst)})
            print(f"[stage_v149] Verified & staged {ck.name} ({dst.stat().st_size/1e6:.2f} MB, sin_inv_max={sin_mx:.4f})")

    # 3. Copy all v149 Python modules & compile-check each one
    for pyf in V149_PY_FILES:
        assert pyf.is_file(), f"Missing module: {pyf}"
        dst = OUT_DIR / pyf.name
        shutil.copy2(str(pyf), str(dst))
        subprocess.run([sys.executable, "-m", "py_compile", str(dst)], check=True)

    # 4. Write dataset-metadata.json + manifest_v149.json
    meta = {
        "title": "CASMI26 v149 Gold Assets (RegioXL v2 + A100 5BB + StageD)",
        "id": "thomasjones98/casmi26-v149-gold-assets",
        "licenses": [{"name": "MIT"}],
    }
    (OUT_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "dataset": meta["id"],
        "regioxl_ckpts": staged_rx,
        "v149_modules": [p.name for p in V149_PY_FILES],
        "total_files": sum(1 for p in OUT_DIR.iterdir() if p.is_file()),
        "total_gb": round(sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file()) / 1e9, 3),
    }
    (OUT_DIR / "manifest_v149.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[stage_v149] MANIFEST:", json.dumps(manifest, indent=2))

    if args.upload:
        tok = os.environ["KAGGLE_API_TOKEN"]
        env = dict(os.environ, KAGGLE_API_TOKEN=tok)
        cmd = ["kaggle", "datasets", "create", "-p", str(OUT_DIR), "--dir-mode", "zip"]
        print("[stage_v149] Uploading private dataset thomasjones98/casmi26-v149-gold-assets ...")
        r = subprocess.run(cmd, env=env, text=True, capture_output=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr)
            raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
