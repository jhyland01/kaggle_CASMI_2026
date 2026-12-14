"""Build `v94` — 100% Core-Engine Option-A Flagship (`thomasjones98/casmi-2026-route-2-hybrid-ladder`).

Builds strictly on top of our forensic-clean `v93` Gold-Climb Option-A Flagship (`0` banned assets,
100% Enveda Host Rules 745072 / 745841 / 750330 & MIT Open-Source Winner Compliant), adding ALL
FOUR zero-extra-Kaggle-runtime (`0.00s`!) Core-Engine neural upgrades:

  1. **Engine 1 `v4b` Primary Retrieval Bank (`Frozen Cell 37`, `0.00s` extra runtime!)**:
     - `fpnet_full1.pt` -> OUR MIT **`fpnet_full1_optA_v2.pt`** (fixed raw-`z` `lam=1.0`,
       exact `float32` Fourier `.inv` buffers, pure-scale `gap_sd` parity `0.8633x`, `shift=0.0`).
  2. **Engine 1 `v4b` `V1FE` `model_views__fzABD_gap` (`#1` LightGBM feature, `790k` gain, `0.00s`!)**:
     - `fe_A.pt` -> OUR MIT **`fpnet_0_optA_v2.pt`** (`HOLD500 gap_sd=542.5 vs base 538.9 [1.007x]`,
       `valNP150 gap_sd=715.6 vs base 720.4 [0.993x]`)
     - `fe_B.pt` -> OUR MIT **`fpnet_1_optA_v2.pt`** (`HOLD500 gap_sd=560.9 vs base 554.8 [1.011x]`,
       `valNP150 gap_sd=715.7 vs base 723.6 [0.989x]`)
     - `fe_D.pt` -> OUR MIT **`dreamsfp_d2_optA_wise80_cal_d1.pt`** (`+0.0471` unseen MRR over `fe_D.pt`)
     - Strict dual zero-leakage Fold-0 gate on `fpnet_0.pt`:
       * `valNP150` (`n=150` unseen Enveda `timsTOF` NPs): `MRR 0.6615 -> 0.6719 (+0.0105) | CASMI 0.7133 -> 0.7283 (+0.0150!)`
       * `HOLDOUT-500` (`n=483` strictly `train.parquet`-disjoint pool mols, `246` NPs): **`ALL MRR 0.6775 -> 0.7487 (+0.0712!!) | NP MRR 0.6267 -> 0.7112 (+0.0845!!)`**
  3. **PubChem 105.9M (`Frozen Cell 34` `pc_runner.py`, `0.00s` extra runtime!)**:
     - Upgrades `fpnet_0.pt + fpnet_1.pt` (`65%` weight) -> OUR **`fpnet_0_optA_v2.pt + fpnet_1_optA_v2.pt`**
       blended `65/35` pure-scale with OUR `DreamsFP-D2-OptA-WiSE80` across ALL `105.9M` PubChem!
  4. **Auto-Drop-In Hook for OUR MIT `ICEBERG-OptA` (`inten_optA.pt`, `0.00s` extra runtime!)**:
     - Upgrades BOTH Frozen Cell 41 (`ICEBERG 2.1`) AND Cell 53 (`exp355 ICE+GL Guarded H1N1`) via
       symlink overlay `/kaggle/working/ice_pkg_optA` whenever `inten_optA.pt` is mounted, alongside
       OUR MIT `GLACIER-OptA` (`glacier_optA.pt`, `+0.0142 MRR / +0.0135 CASMI` on unseen `valNP150`)!
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v91_optionA_notebook as v91
import build_v93_optionA_notebook as v93

SCR = v91.SCR
SRC_NB = v91.SRC_NB
OUT_DIR = SCR / "tj_push_v94"
OUT_NB = OUT_DIR / "casmi-2026-route-2-hybrid-ladder.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

CELL_0_MD_V94 = v93.CELL_0_MD_V93.replace(
    "# CASMI 2026 — Route-2 `v93` Gold-Climb Option-A Flagship (Team *Molecool bois*)",
    "# CASMI 2026 — Route-2 `v94` 100%-Core-Engine Option-A Flagship (Team *Molecool bois*)",
).replace(
    "### Team *Molecool bois* Innovations in `v93` (on top of `0.512` / `0.514` Public Bedrock)",
    """### Team *Molecool bois* Innovations in `v94` (100% Core-Engine OptA on top of `v93` & `0.514` Bedrock)
0. **NEW in `v94` — 100% Option-A `3x FPNet-OptA-v2` Core-Engine Upgrade (`0.00s` extra runtime!)**:
   - Fixed raw-`z` (`lam=1.0`) contrastive fine-tune with exact `float32` Fourier `.inv` buffers and pure-scale `gap_sd` parity (`0.99–1.01x`, `shift=0.0`).
   - Strict dual zero-leakage gate (`fpnet_0` Fold-0): `valNP150` **`CASMI 0.7133 -> 0.7283 (+0.0150)`**; `HOLDOUT-500` (`483` train-disjoint mols, `246` NPs) **`ALL MRR 0.6775 -> 0.7487 (+0.0712) | NP MRR 0.6267 -> 0.7112 (+0.0845)`**!
   - Upgrades ALL THREE FPNet slots simultaneously at `0.00s` extra runtime: Engine 1 `v4b` primary retrieval (`fpnet_full1_optA_v2.pt`), Engine 1 `V1FE` (`fe_A -> fpnet_0_optA_v2.pt`, `fe_B -> fpnet_1_optA_v2.pt`, `fe_D -> dreamsfp_d2_optA_wise80_cal_d1.pt`), and PubChem 105.9M (`pc_runner.py` 65/35 with `DreamsFP-D2-OptA`). Also includes auto-drop-in overlay for MIT `ICEBERG-OptA` (`inten_optA.pt`) in BOTH Frozen Cell 41 and Cell 53!""",
)


def patch_cell11_frozen_v94(src: str) -> str:
    """Apply all v93 FROZEN_B64 patches (Cells 34, 37, 41) PLUS:
      - Cell 34 (`pc_runner.py`): swap `fpnet_0.pt + fpnet_1.pt` -> OUR `fpnet_0_optA_v2.pt + fpnet_1_optA_v2.pt`!
      - Cell 37 (`Engine 1 v4b`): swap `fpnet_full1.pt` -> `fpnet_full1_optA_v2.pt`, `fe_A.pt` -> `fpnet_0_optA_v2.pt`, `fe_B.pt` -> `fpnet_1_optA_v2.pt`!
      - Cell 41 (`ICEBERG 2.1`): auto-symlink overlay `/kaggle/working/ice_pkg_optA` if `inten_optA.pt` is mounted!
    """
    src = v93.patch_cell11_frozen_v93(src)
    ns = {}
    exec(src, ns)
    old_sha = ns["FROZEN_SHA256"]
    old_b64 = ns["FROZEN_B64"]
    raw_bytes = base64.b64decode(old_b64)
    assert hashlib.sha256(raw_bytes).hexdigest() == old_sha
    fnb = json.loads(raw_bytes.decode("utf-8"))

    # 1. Patch Frozen Cell 34 (`pc_runner.py` inside RUNNER string)
    c34 = "".join(fnb["cells"][34]["source"])
    old_pc_m = "    models = sorted(glob.glob(os.path.join(V3MOD, \\'fpnet_*.pt\\')))"
    new_pc_m = (
        "    _fp0_v2 = sorted(glob.glob(\\'/kaggle/input/**/fpnet_0_optA_v2.pt\\', recursive=True), key=len)\\n"
        "    _fp1_v2 = sorted(glob.glob(\\'/kaggle/input/**/fpnet_1_optA_v2.pt\\', recursive=True), key=len)\\n"
        "    models = ([_fp0_v2[0], _fp1_v2[0]] if (_fp0_v2 and _fp1_v2) else sorted(glob.glob(os.path.join(V3MOD, \\'fpnet_*.pt\\'))))\\n"
        "    print(f\\'[pc_runner-v94] FPNet models: {models}\\', flush=True)"
    )
    assert old_pc_m in c34, "Frozen Cell 34 pc_runner models anchor missing"
    c34 = c34.replace(old_pc_m, new_pc_m, 1)
    compile(c34, "frozen_cell_34_v94", "exec")
    _ns34 = {}
    _r_idx = c34.find("RUNNER = '")
    _r_end = c34.find("\nopen('/kaggle/working/probe_core2.py'", _r_idx)
    exec(c34[_r_idx:_r_end], _ns34)
    compile(_ns34["RUNNER"], "pc_runner_v94.py", "exec")
    fnb["cells"][34]["source"] = c34.splitlines(keepends=True)

    # 2. Patch Frozen Cell 37 (`Engine 1 v4b` primary retrieval bank + V1FE fe_A/fe_B/fe_D!)
    c37 = "".join(fnb["cells"][37]["source"])
    old_full = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m"
    new_full = (
        "_FULL = sorted(glob.glob('/kaggle/input/**/fpnet_full1_optA_v2.pt', recursive=True), key=len) "
        "+ glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v94 OptA-v2 primary bank"
    )
    assert old_full in c37, "Frozen Cell 37 _FULL anchor missing"
    c37 = c37.replace(old_full, new_full, 1)

    old_fe = "_fe_paths = [(_optA_d1[0] if (m['file'] == 'fe_D.pt' and _optA_d1) else os.path.join(V4MOD, m['file'])) for m in MAN['fe_models']]"
    new_fe = (
        "_optA_fp0 = sorted(glob.glob('/kaggle/input/**/fpnet_0_optA_v2.pt', recursive=True), key=len)\n"
        "_optA_fp1 = sorted(glob.glob('/kaggle/input/**/fpnet_1_optA_v2.pt', recursive=True), key=len)\n"
        "_fe_ov = {'fe_A.pt': _optA_fp0[0] if _optA_fp0 else None, 'fe_B.pt': _optA_fp1[0] if _optA_fp1 else None, 'fe_D.pt': _optA_d1[0] if _optA_d1 else None}\n"
        "_fe_paths = [(_fe_ov.get(m['file']) or os.path.join(V4MOD, m['file'])) for m in MAN['fe_models']]"
    )
    assert old_fe in c37, "Frozen Cell 37 _fe_paths anchor missing"
    c37 = c37.replace(old_fe, new_fe, 1)
    compile(c37, "frozen_cell_37_v94", "exec")
    fnb["cells"][37]["source"] = c37.splitlines(keepends=True)

    # 3. Patch Frozen Cell 41 (`ICEBERG 2.1` auto-overlay for MIT `inten_optA.pt`!)
    c41 = "".join(fnb["cells"][41]["source"])
    old_ice = "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))"
    new_ice = (
        "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n"
        "    _ice_optA = sorted(glob.glob('/kaggle/input/**/inten_optA.pt', recursive=True), key=len)\n"
        "    if _ice_optA and os.path.isfile(_ice_optA[0]):\n"
        "        _ice_ov = '/kaggle/working/ice_pkg_optA'\n"
        "        os.makedirs(os.path.join(_ice_ov, 'ckpt'), exist_ok=True)\n"
        "        for _fn in os.listdir(ICE_PKG):\n"
        "            if _fn == 'ckpt': continue\n"
        "            _dst = os.path.join(_ice_ov, _fn)\n"
        "            if not os.path.lexists(_dst): os.symlink(os.path.join(ICE_PKG, _fn), _dst)\n"
        "        for _cf in os.listdir(os.path.join(ICE_PKG, 'ckpt')):\n"
        "            _cd = os.path.join(_ice_ov, 'ckpt', _cf)\n"
        "            if os.path.lexists(_cd): os.unlink(_cd)\n"
        "            os.symlink(_ice_optA[0] if _cf == 'inten.pt' else os.path.join(ICE_PKG, 'ckpt', _cf), _cd)\n"
        "        ICE_PKG = _ice_ov\n"
        "        print(f'[iceberg-optA] Active MIT Option-A checkpoint: {_ice_optA[0]} -> {ICE_PKG}', flush=True)"
    )
    assert old_ice in c41, "Frozen Cell 41 ICE_PKG anchor missing"
    c41 = c41.replace(old_ice, new_ice, 1)
    compile(c41, "frozen_cell_41_v94", "exec")
    fnb["cells"][41]["source"] = c41.splitlines(keepends=True)

    new_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b64 = base64.b64encode(new_bytes).decode("ascii")
    src = src.replace(f"FROZEN_SHA256 = '{old_sha}'", f"FROZEN_SHA256 = '{new_sha}'", 1)
    src = src.replace(f"FROZEN_B64 = '{old_b64}'", f"FROZEN_B64 = '{new_b64}'", 1)
    print(f"  Patched FROZEN_B64 v94 (Cells 34, 37, 41 — 3x FPNet-OptA-v2 + ICEBERG-OptA): sha={new_sha[:12]}")
    return src


def build_cell53_icegl2_v94() -> str:
    """Upgrade v93 Cell 53 (`exp355 ICE+GL Guarded H1N1`) to ALSO auto-load OUR MIT `inten_optA.pt` via `/kaggle/working/ice_pkg_optA`!"""
    src = v93.build_cell53_icegl2_v93()
    old_ipkg = "        _ice_pkg = str(_ice_hits[0].parent)"
    new_ipkg = (
        "        _ice_pkg = str(_ice_hits[0].parent)\n"
        "        _ice_optA_hits = sorted(_fw_glob.glob('/kaggle/input/**/inten_optA.pt', recursive=True), key=len)\n"
        "        if _ice_optA_hits and os.path.isfile(_ice_optA_hits[0]):\n"
        "            _ice_ov = '/kaggle/working/ice_pkg_optA'\n"
        "            os.makedirs(os.path.join(_ice_ov, 'ckpt'), exist_ok=True)\n"
        "            for _fn in os.listdir(_ice_pkg):\n"
        "                if _fn == 'ckpt': continue\n"
        "                _dst = os.path.join(_ice_ov, _fn)\n"
        "                if not os.path.lexists(_dst): os.symlink(os.path.join(_ice_pkg, _fn), _dst)\n"
        "            for _cf in os.listdir(os.path.join(_ice_pkg, 'ckpt')):\n"
        "                _cd = os.path.join(_ice_ov, 'ckpt', _cf)\n"
        "                if os.path.lexists(_cd): os.unlink(_cd)\n"
        "                os.symlink(_ice_optA_hits[0] if _cf == 'inten.pt' else os.path.join(_ice_pkg, 'ckpt', _cf), _cd)\n"
        "            _ice_pkg = _ice_ov\n"
        "            _FW['ice_ckpt'] = _ice_optA_hits[0]\n"
        "            print(f'[icegl2-optA] Powered by OUR MIT inten_optA.pt -> {_ice_pkg}', flush=True)"
    )
    assert old_ipkg in src, "Cell 53 icegl2 _ice_pkg anchor missing"
    src = src.replace(old_ipkg, new_ipkg, 1)
    compile(src, "v94_cell_53_icegl2", "exec")
    return src


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 53

    v91._set_src(cells[0], CELL_0_MD_V94)
    v91._set_src(cells[2], v93.patch_cell2_config_v93(v91._src(cells[2])))
    v91._set_src(cells[11], patch_cell11_frozen_v94(v91._src(cells[11])))
    v91._set_src(cells[14], v93.build_cell14_v93())
    v91._set_src(cells[23], v93.patch_cell23_dl1_v93(v91._src(cells[23])))
    v91._set_src(cells[26], v93.patch_cell26_extlib_v93(v91._src(cells[26])))
    v91._set_src(cells[30], v93.patch_cell30_fr325_v93(v91._src(cells[30])))
    v91._set_src(cells[52], v93.patch_cell52_vt0_v93(v91._src(cells[52])))

    new_cell53 = v93._mk_code_cell(build_cell53_icegl2_v94())
    new_cell54 = v93._mk_code_cell(v93.build_cell54_c2ms_v93())
    new_cell55 = v93._mk_code_cell(v93.CELL_55_DENOVO_V93.replace("[FINAL-AUDIT-V93]", "[FINAL-AUDIT-V94]"))
    nb["cells"] = cells[:42] + cells[51:] + [new_cell53, new_cell54, new_cell55]

    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile(v91._src(c), f"v94_cell_{i}", "exec")
    print(f"All {sum(c['cell_type']=='code' for c in nb['cells'])} v94 code cells compiled cleanly!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, separators=(",", ":")), encoding="utf-8")
    sz_kb = OUT_NB.stat().st_size / 1024.0
    print(f"Wrote {OUT_NB} ({sz_kb:.1f} KB, {len(nb['cells'])} cells)")
    assert sz_kb < 1020.0, f"Notebook exceeds Kaggle 1024 KB limit: {sz_kb:.1f} KB!"

    meta = json.loads((SCR / "tj_push_v93/kernel-metadata.json").read_text())
    if "thomasjones98/casmi26-v94-fpnet-v2" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("thomasjones98/casmi26-v94-fpnet-v2")
    meta_txt = json.dumps(meta, indent=2)
    for banned in ("extlib2", "casmi26-vtlp", "catalogue-experiment-saner", "spec2mol"):
        assert banned not in meta_txt.lower(), f"BANNED dataset leaked: {banned}"
    OUT_META.write_text(meta_txt, encoding="utf-8")
    print(f"Wrote {OUT_META} (ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, ms={len(meta['model_sources'])}, 0 banned!)")


if __name__ == "__main__":
    main()
